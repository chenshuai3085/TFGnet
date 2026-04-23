"""
TFGNet v94: FITS-Inspired Frequency Interpolation + v46 Time Branch

Based on FITS (ICLR 2024): operate entirely in complex frequency domain
via a simple linear transform + frequency interpolation.

1. **Low-Pass Filter**: Keep only top-K frequency components (like FITS)
2. **Complex Linear Transform**: Map input freq bins → output freq bins
3. **Frequency Interpolation**: Interpolate to target frequency resolution
4. **PatchMLP Time Branch**: Keep v46's proven PatchMLP for time domain
5. **EIA Fusion**: Combine time and FITS-freq predictions

The key insight from FITS: most of the predictive signal lives in low
frequencies. High frequencies are noise. A simple linear transform in
the low-frequency domain is sufficient.

~100K params.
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


class FrequencyDisentangler(nn.Module):
    def __init__(self, seq_len):
        super().__init__()
        self.freq_len = seq_len // 2 + 1
        init_weights = torch.zeros(self.freq_len)
        for k in range(self.freq_len):
            init_weights[k] = -math.log(1.0 + k)
        self.gate = nn.Parameter(init_weights)

    def forward(self, x_freq):
        g = torch.sigmoid(self.gate)
        trend = x_freq * g
        seasonal = x_freq * (1 - g)
        return trend, seasonal


class MixerBlock(nn.Module):
    def __init__(self, n_tokens, d_model, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.token_mix = nn.Sequential(
            nn.Linear(n_tokens, n_tokens),
            nn.GELU(),
            nn.Dropout(dropout),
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


class PatchMLP(nn.Module):
    def __init__(self, seq_len, pred_len, patch_size=16, d_model=64, n_layers=2, dropout=0.1):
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


class FITSBlock(nn.Module):
    """FITS-style frequency interpolation.

    Low-pass → complex linear → interpolate to target length.
    """
    def __init__(self, seq_len, pred_len, cut_freq=25):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        freq_len = seq_len // 2 + 1
        self.cut_freq = min(cut_freq, freq_len)

        # Complex linear: map cut_freq → cut_freq (real and imag separately)
        self.W_real = nn.Linear(self.cut_freq, self.cut_freq, bias=True)
        self.W_imag = nn.Linear(self.cut_freq, self.cut_freq, bias=True)

        # Small init for stability
        nn.init.xavier_uniform_(self.W_real.weight, gain=0.1)
        nn.init.xavier_uniform_(self.W_imag.weight, gain=0.1)
        nn.init.zeros_(self.W_real.bias)
        nn.init.zeros_(self.W_imag.bias)

    def forward(self, x):
        """
        x: (BC, T) time-domain input
        Returns: (BC, pred_len) prediction
        """
        x_f32 = x.float()
        X = torch.fft.rfft(x_f32, dim=-1)  # (BC, freq_len)

        # Low-pass filter
        X_low = X[:, :self.cut_freq]  # (BC, cut_freq)

        # Complex linear transform (process real/imag with cross-interaction)
        with torch.amp.autocast('cuda', enabled=False):
            # r' = W_r * r - W_i * i (complex multiplication structure)
            # i' = W_r * i + W_i * r
            r, i = X_low.real, X_low.imag
            r_out = self.W_real(r) - self.W_imag(i)
            i_out = self.W_real(i) + self.W_imag(r)
        Y_low = torch.complex(r_out, i_out)  # (BC, cut_freq)

        # Interpolate to target frequency resolution
        target_freq_len = self.pred_len // 2 + 1
        if target_freq_len != self.cut_freq:
            # Pad or truncate
            if target_freq_len <= self.cut_freq:
                Y = Y_low[:, :target_freq_len]
            else:
                Y = F.pad(Y_low, (0, target_freq_len - self.cut_freq))
        else:
            Y = Y_low

        # iFFT to time domain
        y = torch.fft.irfft(Y, n=self.pred_len, dim=-1)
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
        else:
            patch_size = self._select_patch_size()

        self.freq_len = self.seq_len // 2 + 1
        self.target_freq_len = self.pred_len // 2 + 1

        self.revin = RevIN(self.n_vars, affine=False)

        # Frequency disentangler
        self.disentangler = FrequencyDisentangler(self.seq_len)

        # Time branch: PatchMLP on trend
        self.time_branch = PatchMLP(
            self.seq_len, self.pred_len,
            patch_size=patch_size, d_model=d_model,
            n_layers=n_layers, dropout=dropout,
        )
        self.trend_linear = nn.Linear(self.seq_len, self.pred_len)

        # FITS frequency branch: replaces ReIm + FreqExtrap with FITS-style
        self.fits_block = FITSBlock(
            self.seq_len, self.pred_len,
            cut_freq=min(25, self.freq_len),
        )

        # EIA fusion
        self.eia_beta = nn.Parameter(torch.zeros(self.pred_len))

        # TGB
        self.tgb = TemporalGradientBlock(
            self.seq_len, self.pred_len,
            d_hidden=min(32, d_model // 2),
        )

    def _select_patch_size(self):
        T = self.seq_len
        for ps in [24, 16, 12, 8]:
            if T // ps >= 4:
                return ps
        return max(4, T // 6)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        # FFT + disentangle
        x_f32 = x_ci.float()
        X_freq = torch.fft.rfft(x_f32, dim=-1)
        trend_freq, seasonal_freq = self.disentangler(X_freq)

        # Time branch: PatchMLP on trend
        trend_time = torch.fft.irfft(trend_freq, n=T, dim=-1)
        y_trend_mlp = self.time_branch(trend_time)
        y_trend_res = self.trend_linear(trend_time)
        y_trend = y_trend_mlp + y_trend_res

        # FITS frequency branch on seasonal
        seasonal_time = torch.fft.irfft(seasonal_freq, n=T, dim=-1)
        y_seasonal = self.fits_block(seasonal_time)

        # TGB
        y_gradient = self.tgb(x_ci)

        # EIA fusion
        beta = torch.sigmoid(self.eia_beta)
        y = 2.0 * (beta * y_trend + (1 - beta) * y_seasonal) + y_gradient

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
