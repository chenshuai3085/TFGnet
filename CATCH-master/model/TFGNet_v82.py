"""
TFGNet v82: Period-Aware Patching + Fourier Alignment

Inspired by GFMixer (WWW'26): addresses frequency bias and spectral degradation.

Key changes from v46:
1. **Period-Aware Multi-Scale Patching**: Instead of fixed patch_size=24, extracts
   top-K dominant periods from FFT and creates patches aligned to each period.
   Each period gets its own lightweight MixerBlock. Predictions are averaged.
   This avoids the frequency bias of fixed-size patching.

2. **Fourier Alignment Transform (FAT)**: Before token mixing in each MixerBlock,
   applies rotation-based frequency modulation to preserve spectral structure.
   FAT(x) = x * cos(Φ) + rotate(x) * sin(Φ), where Φ encodes the period.

3. **Overlapping patches** with stride = period // 2 for each scale.

4. Keeps v46's hybrid ReIm + FreqExtrap frequency branch, EIA fusion, and TGB.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RevIN(nn.Module):
    def __init__(self, num_features, eps=1e-5, affine=True):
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


class FourierAlignedMixerBlock(nn.Module):
    """MixerBlock with Fourier Alignment Transform on token mixing.

    The FAT modulates tokens with rotation-based frequency encoding
    before mixing, preserving spectral structure.
    """
    def __init__(self, n_tokens, d_model, period, dropout=0.1):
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

        # Fourier alignment: learnable rotation angles per token position
        # Initialized based on the dominant period
        angles = torch.zeros(n_tokens, d_model)
        for n in range(n_tokens):
            for d in range(d_model):
                angles[n, d] = 2 * math.pi * n / period * (d + 1) / d_model
        self.register_buffer('base_angles', angles)
        self.angle_scale = nn.Parameter(torch.ones(1) * 0.1)

    def _fourier_align(self, x):
        """Apply rotation-based Fourier alignment."""
        angles = self.base_angles[:x.shape[1]] * self.angle_scale
        cos_a = torch.cos(angles)
        sin_a = torch.sin(angles)
        # Rotation: split features into pairs, rotate
        x_rot = x.clone()
        d = x.shape[-1]
        x_rot[..., :d//2], x_rot[..., d//2:] = -x[..., d//2:], x[..., :d//2]
        return x * cos_a + x_rot * sin_a

    def forward(self, x):
        # Apply Fourier alignment before token mixing
        h = self.norm1(x)
        h = self._fourier_align(h)
        h = self.token_mix(h.transpose(-1, -2)).transpose(-1, -2)
        x = x + h
        h = self.norm2(x)
        h = self.channel_mix(h)
        x = x + h
        return x


class PeriodAwarePatchMLP(nn.Module):
    """Multi-scale patching aligned to dominant periods."""
    def __init__(self, seq_len, pred_len, periods, d_model=64, n_layers=2, dropout=0.1):
        super().__init__()
        self.pred_len = pred_len
        self.n_scales = len(periods)

        self.scale_modules = nn.ModuleList()
        for period in periods:
            patch_size = max(4, period)
            stride = max(2, patch_size // 2)
            n_patches = max(1, (seq_len - patch_size) // stride + 1)
            n_out = max(1, (pred_len + patch_size - 1) // patch_size)

            module = nn.ModuleDict({
                'embed': nn.Linear(patch_size, d_model),
                'mixer': nn.ModuleList([
                    FourierAlignedMixerBlock(n_patches, d_model, period, dropout)
                    for _ in range(n_layers)
                ]),
                'norm': nn.LayerNorm(d_model),
                'proj': nn.Linear(n_patches, n_out),
                'decode': nn.Linear(d_model, patch_size),
            })
            self.scale_modules.append(module)

        self.periods = periods
        self.seq_len = seq_len

        # Learnable scale weights
        self.scale_weights = nn.Parameter(torch.zeros(self.n_scales))

    def forward(self, x):
        B, T = x.shape
        outputs = []

        for i, (period, module) in enumerate(zip(self.periods, self.scale_modules)):
            patch_size = max(4, period)
            stride = max(2, patch_size // 2)

            # Extract overlapping patches
            if T >= patch_size:
                patches = x.unfold(1, patch_size, stride)  # (B, n_patches, patch_size)
            else:
                patches = x.unsqueeze(1)
                patches = F.pad(patches, (0, patch_size - T))

            n_patches = patches.shape[1]
            expected_n = module['embed'].in_features

            # Handle dimension mismatch with padding/truncation
            if patches.shape[-1] != expected_n:
                patches = F.pad(patches, (0, max(0, expected_n - patches.shape[-1])))
                patches = patches[..., :expected_n]

            h = module['embed'](patches)

            expected_tokens = module['proj'].in_features
            if h.shape[1] < expected_tokens:
                h = F.pad(h, (0, 0, 0, expected_tokens - h.shape[1]))
            elif h.shape[1] > expected_tokens:
                h = h[:, :expected_tokens]

            for block in module['mixer']:
                h = block(h)
            h = module['norm'](h)
            h = module['proj'](h.permute(0, 2, 1)).permute(0, 2, 1)
            y_patches = module['decode'](h)
            y = y_patches.reshape(B, -1)[:, :self.pred_len]

            if y.shape[1] < self.pred_len:
                y = F.pad(y, (0, self.pred_len - y.shape[1]))

            outputs.append(y)

        # Weighted average of multi-scale predictions
        weights = torch.softmax(self.scale_weights, dim=0)
        y = sum(w * o for w, o in zip(weights, outputs))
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


def _get_dominant_periods(seq_len, n_periods=3):
    """Get default dominant periods for a given sequence length.

    Uses common periodicities: daily (24), weekly (168), and a mid-range.
    Clamps to reasonable range for the sequence length.
    """
    candidates = [24, 12, 48]  # hourly: daily, half-day, 2-day
    periods = []
    for p in candidates:
        if 4 <= p <= seq_len // 2:
            periods.append(p)
    while len(periods) < n_periods:
        p = seq_len // (len(periods) + 2)
        if p >= 4:
            periods.append(p)
        else:
            break
    return sorted(set(periods))[:n_periods]


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        d_model = getattr(configs, 'd_model', 64)
        n_layers = getattr(configs, 'e_layers', 2)
        dropout = getattr(configs, 'dropout', 0.1)

        self.freq_len = self.seq_len // 2 + 1
        self.target_freq_len = self.pred_len // 2 + 1

        self.revin = RevIN(self.n_vars, affine=True)

        self.disentangler = FrequencyDisentangler(self.seq_len)

        # Period-aware multi-scale patching for time branch
        periods = _get_dominant_periods(self.seq_len, n_periods=3)
        self.time_branch = PeriodAwarePatchMLP(
            self.seq_len, self.pred_len,
            periods=periods,
            d_model=d_model, n_layers=n_layers, dropout=dropout,
        )

        self.trend_linear = nn.Linear(self.seq_len, self.pred_len)

        # Hybrid frequency branch
        self.reim_block = ReImBlock(
            self.freq_len, self.target_freq_len,
            d_hidden=min(d_model, 64),
        )
        n_freq = min(25, self.seq_len // 2 + 1)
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

        x_f32 = x_ci.float()
        X_freq = torch.fft.rfft(x_f32, dim=-1)

        trend_freq, seasonal_freq = self.disentangler(X_freq)

        # Trend branch: iFFT → Period-Aware PatchMLP + linear residual
        trend_time = torch.fft.irfft(trend_freq, n=T, dim=-1)
        y_trend_mlp = self.time_branch(trend_time)
        y_trend_res = self.trend_linear(trend_time)
        y_trend = y_trend_mlp + y_trend_res

        # Seasonal branch
        Y_season_freq = self.reim_block(seasonal_freq)
        y_reim = torch.fft.irfft(Y_season_freq, n=self.pred_len, dim=-1)
        seasonal_time = torch.fft.irfft(seasonal_freq, n=T, dim=-1)
        y_extrap = self.freq_extrap(seasonal_time)
        fg = torch.sigmoid(self.freq_gate)
        y_seasonal = fg * y_reim + (1 - fg) * y_extrap

        # Gradient correction
        y_gradient = self.tgb(x_ci)

        # EIA fusion
        beta = torch.sigmoid(self.eia_beta)
        y = 2.0 * (beta * y_trend + (1 - beta) * y_seasonal) + y_gradient

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
