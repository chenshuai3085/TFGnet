"""
TFGNet v72: EMA Decomposition + Dual CNN/Freq Architecture

Key changes from v46/v71:
1. **EMA decomposition** (from xPatch) replaces learnable frequency disentangler.
   Exponential Moving Average decomposes into trend (slow) and seasonal (fast).
   Unlike frequency disentangler, EMA operates in time domain — no frequency leakage.

2. **Trend branch**: Linear bottleneck (like xPatch) — simple but effective.
   Trend is smooth, doesn't need complex modeling.

3. **Seasonal branch**: Overlapping patch CNN + frequency-aware head.
   CNN captures local periodic patterns; frequency head extrapolates harmonics.

4. Removes TGB (temporal gradient) — its function is subsumed by EMA decomposition
   which already captures rate-of-change patterns.

Hypothesis: Frequency-domain disentanglement may be imprecise (learned gates could
be suboptimal). EMA is a well-established signal processing primitive that gives
clean trend/seasonal separation. Combined with overlapping CNN for seasonal and
simple linear for trend, this should improve mid-range predictions (192/336).
"""

import math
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


class EMADecomposition(nn.Module):
    """Exponential Moving Average decomposition (xPatch style).
    Learnable smoothing factor alpha per variable.
    """
    def __init__(self, n_features=1):
        super().__init__()
        self.alpha_logit = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        """
        x: (B, T) — single variate (CI mode)
        Returns: trend (B, T), seasonal (B, T)
        """
        alpha = torch.sigmoid(self.alpha_logit)
        B, T = x.shape

        # EMA computation (vectorized for efficiency)
        trend = torch.zeros_like(x)
        trend[:, 0] = x[:, 0]
        for t in range(1, T):
            trend[:, t] = alpha * x[:, t] + (1 - alpha) * trend[:, t - 1]

        seasonal = x - trend
        return trend, seasonal


class EMADecompositionFast(nn.Module):
    """Fast EMA decomposition using convolution with exponential kernel."""
    def __init__(self, seq_len, kernel_size=25):
        super().__init__()
        self.alpha_logit = nn.Parameter(torch.tensor(0.0))
        self.seq_len = seq_len
        self.kernel_size = kernel_size

    def forward(self, x):
        alpha = torch.sigmoid(self.alpha_logit)
        B, T = x.shape

        # Build EMA kernel: [alpha, alpha*(1-alpha), alpha*(1-alpha)^2, ...]
        k = torch.arange(self.kernel_size, device=x.device, dtype=x.dtype)
        kernel = alpha * ((1 - alpha) ** k)
        kernel = kernel / kernel.sum()  # Normalize
        kernel = kernel.flip(0).unsqueeze(0).unsqueeze(0)  # (1, 1, K)

        # Apply as 1D convolution with causal padding
        x_pad = F.pad(x.unsqueeze(1), (self.kernel_size - 1, 0), mode='replicate')
        trend = F.conv1d(x_pad, kernel).squeeze(1)

        seasonal = x - trend
        return trend, seasonal


class DepthwiseSepConvBlock(nn.Module):
    def __init__(self, n_patches, d_model, kernel_size=5, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        pad = kernel_size // 2
        self.dw_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=kernel_size,
                      padding=pad, groups=d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.pw_conv = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        h = self.norm1(x)
        h = self.dw_conv(h.transpose(1, 2)).transpose(1, 2)
        x = x + h
        h = self.norm2(x)
        h = self.pw_conv(h)
        x = x + h
        return x


class OverlapPatchCNN(nn.Module):
    def __init__(self, seq_len, pred_len, patch_size=16, stride=8,
                 d_model=64, n_layers=2, dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride
        self.pred_len = pred_len
        self.n_patches = (seq_len - patch_size) // stride + 1
        self.n_out_patches = max(1, (pred_len + patch_size - 1) // patch_size)

        self.patch_embed = nn.Linear(patch_size, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)

        self.blocks = nn.ModuleList([
            DepthwiseSepConvBlock(self.n_patches, d_model, kernel_size=5, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.temporal_proj = nn.Linear(self.n_patches, self.n_out_patches)
        self.patch_decode = nn.Linear(d_model, patch_size)

    def forward(self, x):
        B, T = x.shape
        patches = x.unfold(1, self.patch_size, self.stride)
        h = self.patch_embed(patches) + self.pos_embed
        for block in self.blocks:
            h = block(h)
        h = self.norm(h)
        h = self.temporal_proj(h.permute(0, 2, 1)).permute(0, 2, 1)
        y_patches = self.patch_decode(h)
        y = y_patches.reshape(B, -1)[:, :self.pred_len]
        return y


class ReImBlock(nn.Module):
    def __init__(self, freq_in, freq_out, d_hidden=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(freq_in, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, freq_out),
        )
        nn.init.xavier_uniform_(self.mlp[0].weight, gain=0.5)
        nn.init.xavier_uniform_(self.mlp[2].weight, gain=0.1)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, x_complex):
        with torch.amp.autocast('cuda', enabled=False):
            real_out = self.mlp(x_complex.real.float())
            imag_out = self.mlp(x_complex.imag.float())
        return torch.complex(real_out, imag_out)


class FrequencyExtrapolation(nn.Module):
    def __init__(self, seq_len, pred_len, n_freq=25, d_hidden=32):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        freq_in = seq_len // 2 + 1
        self.n_freq = min(n_freq, freq_in)
        total_len = seq_len + pred_len
        self.target_freq = total_len // 2 + 1
        in_dim = self.n_freq * 2
        out_dim = self.target_freq * 2
        self.freq_net = nn.Sequential(
            nn.Linear(in_dim, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, out_dim),
        )
        nn.init.xavier_uniform_(self.freq_net[0].weight, gain=0.5)
        nn.init.xavier_uniform_(self.freq_net[2].weight, gain=0.1)
        nn.init.zeros_(self.freq_net[2].bias)

    def forward(self, x):
        x_f32 = x.float()
        X_f = torch.fft.rfft(x_f32, dim=-1)
        X_low = X_f[:, :self.n_freq]
        x_ri = torch.cat([X_low.real, X_low.imag], dim=-1)
        with torch.amp.autocast('cuda', enabled=False):
            y_ri = self.freq_net(x_ri.float())
        Y_real = y_ri[:, :self.target_freq]
        Y_imag = y_ri[:, self.target_freq:]
        Y_f = torch.complex(Y_real, Y_imag)
        total_len = self.seq_len + self.pred_len
        y_full = torch.fft.irfft(Y_f, n=total_len, dim=-1)
        y = y_full[:, self.seq_len:]
        return y


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        d_model = getattr(configs, 'd_model', 64)
        n_layers = getattr(configs, 'e_layers', 2)
        dropout = getattr(configs, 'dropout', 0.1)

        n_heads = getattr(configs, 'n_heads', 0)
        if n_heads >= 4 and self.seq_len // n_heads >= 4:
            patch_size = n_heads
            stride = max(1, patch_size // 2)
        else:
            patch_size = 16
            stride = 8

        self.freq_len = self.seq_len // 2 + 1
        self.target_freq_len = self.pred_len // 2 + 1

        self.revin = RevIN(self.n_vars, affine=False)

        # EMA Decomposition (replaces frequency disentangler)
        self.decomp = EMADecompositionFast(self.seq_len, kernel_size=25)

        # Trend branch: Simple linear (trend is smooth, no need for complex modeling)
        self.trend_proj = nn.Linear(self.seq_len, self.pred_len)

        # Seasonal branch: OverlapPatchCNN + frequency head
        self.seasonal_cnn = OverlapPatchCNN(
            self.seq_len, self.pred_len,
            patch_size=patch_size, stride=stride,
            d_model=d_model, n_layers=n_layers, dropout=dropout,
        )

        # Frequency head for seasonal: ReIm + FreqExtrap
        self.reim_block = ReImBlock(
            self.freq_len, self.target_freq_len,
            d_hidden=min(d_model, 64),
        )
        n_freq = min(25, self.freq_len)
        self.freq_extrap = FrequencyExtrapolation(
            self.seq_len, self.pred_len,
            n_freq=n_freq, d_hidden=min(d_model, 32),
        )
        self.freq_gate = nn.Parameter(torch.zeros(self.pred_len))

        # Fusion gate: balance CNN seasonal vs frequency seasonal
        self.cnn_freq_gate = nn.Parameter(torch.zeros(self.pred_len))

        # EIA: trend/seasonal balance
        self.eia_beta = nn.Parameter(torch.zeros(self.pred_len))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        # EMA Decomposition (in time domain)
        trend, seasonal = self.decomp(x_ci)

        # Trend branch: simple linear projection
        y_trend = self.trend_proj(trend)

        # Seasonal branch path 1: Overlapping Patch CNN
        y_seasonal_cnn = self.seasonal_cnn(seasonal)

        # Seasonal branch path 2: Frequency processing
        S_freq = torch.fft.rfft(seasonal.float(), dim=-1)
        # ReIm path
        Y_season_freq = self.reim_block(S_freq)
        y_reim = torch.fft.irfft(Y_season_freq, n=self.pred_len, dim=-1)
        # FreqExtrap path
        y_extrap = self.freq_extrap(seasonal)
        # Hybrid frequency
        fg = torch.sigmoid(self.freq_gate)
        y_seasonal_freq = fg * y_reim + (1 - fg) * y_extrap

        # Fuse CNN and frequency seasonal predictions
        cg = torch.sigmoid(self.cnn_freq_gate)
        y_seasonal = cg * y_seasonal_cnn + (1 - cg) * y_seasonal_freq

        # EIA fusion: trend + seasonal
        beta = torch.sigmoid(self.eia_beta)
        y = 2.0 * (beta * y_trend + (1 - beta) * y_seasonal)

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
