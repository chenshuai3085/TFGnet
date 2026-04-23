"""
TFGNet v74: Fixed Low-Pass Decomposition + Overlapping Patch CNN

Key insight from parameter analysis: v46's learnable disentangler collapses —
it sends 97% of signal to seasonal, making the trend branch nearly useless.
The EIA then gives ~48% weight to a nearly-empty trend prediction.

v74 forces a meaningful decomposition using a FIXED low-pass filter:
- Trend = top-K frequency components (K = seq_len // period, period=24 for hourly)
- Seasonal = remaining frequencies
This guarantees the trend branch receives a real signal.

Also uses overlapping patch CNN for the trend branch since it showed slight
improvement at pred=192 in v71.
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


class FixedLowPassDecomposition(nn.Module):
    """Fixed frequency-domain decomposition with smooth transition.

    Uses a soft low-pass filter: sigmoid centered at cutoff frequency.
    The cutoff is fixed (not learnable) to prevent collapse.
    The transition width is slightly learnable for flexibility.
    """
    def __init__(self, seq_len, cutoff_period=24):
        super().__init__()
        self.freq_len = seq_len // 2 + 1
        # Cutoff frequency index for the given period
        # For hourly data with period=24: cutoff = seq_len / 24
        self.cutoff = seq_len / cutoff_period

        # Build fixed smooth gate
        freq_idx = torch.arange(self.freq_len, dtype=torch.float32)
        # Sigmoid transition: trend weight drops from 1 to 0 around cutoff
        # Width parameter controls transition sharpness
        self.register_buffer('freq_idx', freq_idx)
        self.width = nn.Parameter(torch.tensor(2.0))  # learnable sharpness

    def forward(self, x_freq):
        w = torch.clamp(self.width, min=0.5, max=10.0)
        gate = torch.sigmoid(-(self.freq_idx - self.cutoff) / w)
        trend = x_freq * gate
        seasonal = x_freq * (1 - gate)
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


class TemporalGradientBlock(nn.Module):
    def __init__(self, seq_len, pred_len, d_hidden=32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(2, d_hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(d_hidden, d_hidden, kernel_size=3, padding=1),
        )
        self.task_gate = nn.Parameter(torch.zeros(2))
        self.proj = nn.Linear(seq_len - 1, pred_len)
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        B, T = x.shape
        trend = x[:, 1:] - x[:, :-1]
        accel = trend[:, 1:] - trend[:, :-1]
        accel = F.pad(accel, (1, 0))
        grads = torch.stack([trend, accel], dim=1)
        features = self.conv(grads)
        alpha = torch.softmax(self.task_gate, dim=0)
        gated = alpha[0] * grads[:, 0:1, :] + alpha[1] * grads[:, 1:2, :]
        combined = features.mean(dim=1) + gated.squeeze(1)
        correction = self.proj(combined) * self.scale
        return correction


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

        # FIXED Low-Pass Decomposition (prevents collapse)
        self.decomp = FixedLowPassDecomposition(self.seq_len, cutoff_period=24)

        # Trend Branch: OverlapPatchCNN + linear residual
        self.time_branch = OverlapPatchCNN(
            self.seq_len, self.pred_len,
            patch_size=patch_size, stride=stride,
            d_model=d_model, n_layers=n_layers, dropout=dropout,
        )
        self.trend_linear = nn.Linear(self.seq_len, self.pred_len)

        # Seasonal Branch: ReIm + FreqExtrap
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

        # EIA fusion
        self.eia_beta = nn.Parameter(torch.zeros(self.pred_len))

        # TGB
        self.tgb = TemporalGradientBlock(
            self.seq_len, self.pred_len,
            d_hidden=min(32, d_model // 2),
        )

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        # FFT
        x_f32 = x_ci.float()
        X_freq = torch.fft.rfft(x_f32, dim=-1)

        # Fixed low-pass decomposition
        trend_freq, seasonal_freq = self.decomp(X_freq)

        # Trend branch: iFFT → OverlapPatchCNN + linear
        trend_time = torch.fft.irfft(trend_freq, n=T, dim=-1)
        y_trend_cnn = self.time_branch(trend_time)
        y_trend_res = self.trend_linear(trend_time)
        y_trend = y_trend_cnn + y_trend_res

        # Seasonal branch: ReIm + FreqExtrap
        Y_season_freq = self.reim_block(seasonal_freq)
        y_reim = torch.fft.irfft(Y_season_freq, n=self.pred_len, dim=-1)
        seasonal_time = torch.fft.irfft(seasonal_freq, n=T, dim=-1)
        y_extrap = self.freq_extrap(seasonal_time)
        fg = torch.sigmoid(self.freq_gate)
        y_seasonal = fg * y_reim + (1 - fg) * y_extrap

        # TGB correction
        y_gradient = self.tgb(x_ci)

        # EIA fusion
        beta = torch.sigmoid(self.eia_beta)
        y = 2.0 * (beta * y_trend + (1 - beta) * y_seasonal) + y_gradient

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
