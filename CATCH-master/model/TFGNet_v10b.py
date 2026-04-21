"""
TFGNet v10b: Multi-Scale Patch-Decompose-Spectral Network

Improvement over v10: multi-scale patching captures patterns at different
temporal granularities. Inspired by PatchMLP (AAAI 2025).

- Small patches (8): high-frequency local dynamics
- Medium patches (16): standard temporal patterns
- Large patches (32): longer-range context

Also adds temporal gradient features (1st-order differences) inspired by
GFMixer (WWW 2026) to capture rate-of-change information.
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


class MultiScalePatchLinear(nn.Module):
    """
    Multi-scale patch embedding + cross-patch mixing + prediction head.
    Uses 3 scales to capture patterns at different temporal granularities.
    """
    def __init__(self, seq_len, pred_len, d_model=32, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len

        patch_configs = []
        for p_len, p_stride in [(8, 4), (16, 8), (32, 16)]:
            if p_len <= seq_len:
                n_p = (seq_len - p_len) // p_stride + 1
                d_scale = d_model // 3 + (1 if d_model % 3 > len(patch_configs) else 0)
                patch_configs.append((p_len, p_stride, n_p, d_scale))

        self.patch_configs = patch_configs
        self.n_scales = len(patch_configs)

        self.patch_embeds = nn.ModuleList()
        self.patch_norms = nn.ModuleList()
        total_tokens = 0
        total_dim = 0
        for p_len, p_stride, n_p, d_scale in patch_configs:
            self.patch_embeds.append(nn.Linear(p_len, d_scale))
            self.patch_norms.append(nn.LayerNorm(d_scale))
            total_tokens += n_p
            total_dim += n_p * d_scale

        self.total_dim = total_dim
        self.dropout = nn.Dropout(dropout)

        self.head = nn.Sequential(
            nn.Linear(total_dim, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, pred_len),
        )

    def forward(self, x):
        """x: [B*C, T] -> [B*C, pred_len]"""
        features = []
        for i, (p_len, p_stride, n_p, d_scale) in enumerate(self.patch_configs):
            patches = x.unfold(dimension=-1, size=p_len, step=p_stride)
            z = self.patch_embeds[i](patches)
            z = self.patch_norms[i](z)
            z = self.dropout(z)
            features.append(z.reshape(z.shape[0], -1))

        feat = torch.cat(features, dim=-1)
        return self.head(feat)


class TemporalGradient(nn.Module):
    """
    Compute temporal gradients (1st-order differences) and project to prediction.
    Captures rate-of-change information that value-based methods miss.
    """
    def __init__(self, seq_len, pred_len, dropout=0.1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(seq_len - 1, pred_len),
        )

    def forward(self, x):
        """x: [B*C, T] -> [B*C, pred_len]"""
        grad = x[:, 1:] - x[:, :-1]
        return self.proj(grad)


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
    TFGNet v10b: Multi-Scale Patch-Decompose-Spectral Network

    Four-branch prediction:
    - Seasonal: Multi-scale patch-based (local patterns at 3 granularities)
    - Trend: Global linear (smooth trends)
    - Gradient: Temporal differences (rate-of-change)
    - Spectral: FFT-based MLP (frequency correction)
    """
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        d_model = getattr(configs, 'd_model', 32)
        dropout = getattr(configs, 'dropout', 0.1)
        moving_avg = getattr(configs, 'moving_avg', 25)

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))
        self.decomposition = SeriesDecomposition(kernel_size=moving_avg)

        self.ms_patch_seasonal = MultiScalePatchLinear(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            d_model=d_model,
            dropout=dropout,
        )

        self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

        self.temporal_gradient = TemporalGradient(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            dropout=dropout,
        )

        self.spectral_residual = SpectralResidual(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            d_hidden=d_model * 2,
            dropout=dropout,
        )

        self.gradient_scale = nn.Parameter(torch.tensor(0.1))
        self.spectral_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        seasonal, trend = self.decomposition(x_ci)

        y_seasonal = self.ms_patch_seasonal(seasonal)
        y_trend = self.linear_trend(trend)
        y_base = y_seasonal + y_trend

        y_gradient = self.temporal_gradient(x_ci)
        y_spectral = self.spectral_residual(x_ci)

        g_scale = torch.tanh(self.gradient_scale) * 0.3
        s_scale = torch.tanh(self.spectral_scale) * 0.3
        y = y_base + g_scale * y_gradient + s_scale * y_spectral

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
