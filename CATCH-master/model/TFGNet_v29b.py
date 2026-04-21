"""
TFGNet v29b: Multi-Scale PatchMLP with asymmetric scale dimensions

v29's multi-scale approach showed promise (0.3753) but had too few params
per scale (d=32). This variant uses asymmetric allocation:
  - Primary scale (ps=24): d_model=48, 2 layers (captures daily patterns)
  - Fine scale (ps=12): d_model=24, 1 layer (captures sub-daily patterns)
  - Coarse scale (ps=48): d_model=24, 1 layer (captures multi-day patterns)

Total params ≈ similar to v26 (~60K), but spread across 3 scales.

Also adds spectral-guided scale routing: instead of fixed softmax weights,
use FFT magnitudes at each scale's frequency to weight the scales.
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


class MixerBlock(nn.Module):
    def __init__(self, n_tokens, d_model, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.token_mix = nn.Sequential(
            nn.Linear(n_tokens, n_tokens),
            nn.GELU(),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.channel_mix = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        h = self.norm1(x)
        h = self.token_mix(h.transpose(-1, -2)).transpose(-1, -2)
        x = x + h
        h = self.norm2(x)
        h = self.channel_mix(h)
        x = x + h
        return x


class ScalePatchMLP(nn.Module):
    def __init__(self, seq_len, pred_len, patch_size, d_model=32, n_layers=2, dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        self.pred_len = pred_len
        self.n_patches = seq_len // patch_size
        self.n_out_patches = max(1, (pred_len + patch_size - 1) // patch_size)

        self.patch_embed = nn.Linear(patch_size, d_model)
        self.mixer = nn.ModuleList([
            MixerBlock(self.n_patches, d_model, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.temporal_proj = nn.Linear(self.n_patches, self.n_out_patches)
        self.patch_decode = nn.Linear(d_model, patch_size)

    def forward(self, x):
        B, T = x.shape
        x_trim = x[:, :self.n_patches * self.patch_size]
        patches = x_trim.reshape(B, self.n_patches, self.patch_size)

        h = self.patch_embed(patches)
        for block in self.mixer:
            h = block(h)
        h = self.norm(h)

        h = self.temporal_proj(h.permute(0, 2, 1)).permute(0, 2, 1)
        y_patches = self.patch_decode(h)
        y = y_patches.reshape(B, -1)[:, :self.pred_len]
        return y


class SpectralRouter(nn.Module):
    """Route predictions across scales based on input spectral content."""
    def __init__(self, seq_len, n_scales):
        super().__init__()
        freq_dim = seq_len // 2 + 1
        self.router = nn.Sequential(
            nn.Linear(freq_dim, n_scales),
        )
        nn.init.zeros_(self.router[0].bias)
        nn.init.xavier_uniform_(self.router[0].weight, gain=0.1)

    def forward(self, x):
        X_f = torch.fft.rfft(x.float(), dim=-1)
        mag = X_f.abs()
        weights = F.softmax(self.router(mag), dim=-1)
        return weights


class SpectralResidualBranch(nn.Module):
    def __init__(self, seq_len, pred_len, d_hidden=32):
        super().__init__()
        freq_dim = seq_len // 2 + 1
        self.fc = nn.Sequential(
            nn.Linear(freq_dim * 2, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, pred_len),
        )
        nn.init.xavier_uniform_(self.fc[0].weight, gain=0.5)
        nn.init.xavier_uniform_(self.fc[2].weight, gain=0.1)

    def forward(self, x):
        X_f = torch.fft.rfft(x.float(), dim=-1)
        spec_feat = torch.cat([X_f.real, X_f.imag], dim=-1)
        return self.fc(spec_feat)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        moving_avg = getattr(configs, 'moving_avg', 49)
        d_model = getattr(configs, 'd_model', 64)
        n_layers = getattr(configs, 'e_layers', 2)
        dropout = getattr(configs, 'dropout', 0.1)

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))
        self.decomposition = SeriesDecomposition(kernel_size=moving_avg)

        # Determine valid scales and their configs
        # Primary scale (daily): larger model
        # Auxiliary scales: smaller models
        scale_configs = []
        if self.seq_len // 12 >= 2:
            scale_configs.append((12, max(16, d_model // 3), max(1, n_layers - 1)))
        scale_configs.append((24, max(16, d_model * 2 // 3), n_layers))  # primary
        if self.seq_len // 48 >= 2:
            scale_configs.append((48, max(16, d_model // 3), max(1, n_layers - 1)))

        self.patch_sizes = [s[0] for s in scale_configs]
        self.n_scales = len(scale_configs)

        self.scale_mlps = nn.ModuleList([
            ScalePatchMLP(
                self.seq_len, self.pred_len,
                patch_size=ps, d_model=dm, n_layers=nl, dropout=dropout,
            )
            for ps, dm, nl in scale_configs
        ])

        # Spectral router for input-dependent scale weighting
        self.spectral_router = SpectralRouter(self.seq_len, self.n_scales)

        # Spectral residual
        self.spectral_branch = SpectralResidualBranch(
            self.seq_len, self.pred_len, d_hidden=min(d_model, 32)
        )
        self.spectral_scale = nn.Parameter(torch.tensor(0.5))

        # Trend
        self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        seasonal, trend = self.decomposition(x_ci)

        # Multi-scale predictions with spectral routing
        scale_preds = torch.stack([mlp(seasonal) for mlp in self.scale_mlps], dim=-1)  # [B*C, H, n_scales]
        scale_weights = self.spectral_router(seasonal)  # [B*C, n_scales]
        y_seasonal = (scale_preds * scale_weights.unsqueeze(1)).sum(dim=-1)  # [B*C, H]

        # Spectral residual
        y_spec = self.spectral_branch(seasonal)
        alpha = torch.sigmoid(self.spectral_scale)
        y_seasonal = y_seasonal + alpha * y_spec

        # Trend
        y_trend = self.linear_trend(trend)

        y = y_seasonal + y_trend

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
