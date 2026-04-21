"""
TFGNet v10: Patch-Decompose-Spectral Network

Key insight: v8c's global linear seasonal predictor misses local temporal patterns.
Patching-based methods (PatchTST, xPatch) consistently outperform global methods
because they capture local dynamics within consecutive time windows.

Architecture:
  Input [B, T, C] -> RevIN -> Channel-independent [B*C, T]
  -> Decompose: seasonal + trend
  -> Seasonal: Patch-based linear (unfold -> embed -> cross-patch mix -> predict)
  -> Trend: Global linear (trends are smooth, no need for patches)
  -> Spectral: FFT -> learnable importance -> MLP (same as v8c)
  -> Output: y_seasonal + y_trend + scale * y_spectral -> RevIN denorm

Combines:
- PatchTST's patching for local pattern capture
- DLinear's decomposition for trend/seasonal split
- v8c's spectral residual for frequency-domain correction
All while staying under 100K params.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RevIN(nn.Module):
    def __init__(self, num_features, eps=1e-5, affine=False):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x, mode):
        if mode == 'norm':
            self.mean = x.mean(dim=1, keepdim=True).detach()
            self.stdev = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
            x = (x - self.mean) / self.stdev
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
        elif mode == 'denorm':
            if self.affine:
                x = (x - self.affine_bias) / (self.affine_weight + self.eps)
            x = x * self.stdev + self.mean
        return x


class SeriesDecomposition(nn.Module):
    def __init__(self, kernel_size=25):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=padding)

    def forward(self, x):
        trend = self.avg(x.unsqueeze(1)).squeeze(1)
        seasonal = x - trend
        return seasonal, trend


class PatchLinear(nn.Module):
    """
    Patch-based linear predictor for seasonal component.

    Unlike global linear (seq_len -> pred_len), this:
    1. Splits input into overlapping patches to capture local patterns
    2. Embeds each patch into a latent space
    3. Mixes information across patches (temporal mixing)
    4. Projects to prediction length
    """
    def __init__(self, seq_len, pred_len, patch_len=16, stride=8, d_model=32, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.patch_len = patch_len
        self.stride = stride

        self.n_patches = (seq_len - patch_len) // stride + 1

        self.patch_embed = nn.Linear(patch_len, d_model)

        self.temporal_mixer = nn.Sequential(
            nn.Linear(self.n_patches, self.n_patches * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.n_patches * 2, self.n_patches),
        )
        self.norm = nn.LayerNorm(d_model)

        self.head = nn.Linear(self.n_patches * d_model, pred_len)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """x: [B*C, T] -> [B*C, pred_len]"""
        patches = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        z = self.patch_embed(patches)
        z = self.dropout(z)

        z_t = z.permute(0, 2, 1)
        z_t = self.temporal_mixer(z_t)
        z = z + z_t.permute(0, 2, 1)
        z = self.norm(z)

        z = z.reshape(z.shape[0], -1)
        return self.head(z)


class SpectralResidual(nn.Module):
    def __init__(self, seq_len, pred_len, d_hidden=64, dropout=0.1):
        super().__init__()
        freq_dim = seq_len // 2 + 1
        self.freq_importance = nn.Parameter(torch.ones(freq_dim))
        self.freq_mlp = nn.Sequential(
            nn.Linear(freq_dim * 2, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, pred_len),
        )

    def forward(self, x):
        X = torch.fft.rfft(x.float(), dim=-1)
        importance = torch.sigmoid(self.freq_importance)
        X_weighted = X * importance
        feat = torch.cat([X_weighted.real, X_weighted.imag], dim=-1)
        return self.freq_mlp(feat)


class Model(nn.Module):
    """
    TFGNet v10: Patch-Decompose-Spectral Network

    Three-branch prediction:
    - Seasonal: Patch-based linear (local pattern capture)
    - Trend: Global linear (smooth long-range trends)
    - Spectral: FFT-based MLP residual (frequency-domain correction)
    """
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        patch_len = getattr(configs, 'patch_size', 16)
        stride = getattr(configs, 'patch_stride', 8)
        d_model = getattr(configs, 'd_model', 32)
        dropout = getattr(configs, 'dropout', 0.1)
        moving_avg = getattr(configs, 'moving_avg', 25)

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))
        self.decomposition = SeriesDecomposition(kernel_size=moving_avg)

        self.patch_seasonal = PatchLinear(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            patch_len=patch_len,
            stride=stride,
            d_model=d_model,
            dropout=dropout,
        )

        self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

        self.spectral_residual = SpectralResidual(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            d_hidden=d_model * 2,
            dropout=dropout,
        )

        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        seasonal, trend = self.decomposition(x_ci)

        y_seasonal = self.patch_seasonal(seasonal)
        y_trend = self.linear_trend(trend)
        y_base = y_seasonal + y_trend

        y_spectral = self.spectral_residual(x_ci)
        scale = torch.tanh(self.residual_scale) * 0.5
        y = y_base + scale * y_spectral

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
