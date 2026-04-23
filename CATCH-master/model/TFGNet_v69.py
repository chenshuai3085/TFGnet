"""
TFGNet v69: FilterNet-Inspired Frequency Processing

Key insight from FilterNet (NeurIPS 2024), FreTS, FITS:
All successful frequency-domain models process on the INPUT frequency grid,
then project to pred_len in the time domain. Our ReIm block tries to predict
coefficients on the output's frequency grid — an ill-posed interpolation when
pred_len != seq_len.

v69 replaces the ReIm block with:
1. **Learnable Frequency Filter**: Complex-valued filter W ∈ C^{freq_len}
   applied element-wise to input spectrum (like FilterNet's PaiFilter).
   This is a circular convolution — stays on the input grid.
2. **Time-domain projection**: IFFT back to seq_len, then Linear(seq_len → pred_len).
   The length change happens in time domain where it's well-defined.

All other components unchanged from v46 (disentangler, PatchMLP, TGB, EIA).
The FreqExtrap path is kept as-is since it already handles long horizons well.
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


class FrequencyFilter(nn.Module):
    """Learnable complex frequency filter (FilterNet-inspired).

    Instead of mapping freq_in → freq_out with an MLP (ReIm block),
    this applies a learnable element-wise filter on the INPUT frequency grid,
    then projects to pred_len in the time domain.

    This avoids the frequency resolution mismatch problem entirely.
    """
    def __init__(self, seq_len, pred_len):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        freq_len = seq_len // 2 + 1

        # Learnable complex filter: W_real + j*W_imag, init near identity
        self.W_real = nn.Parameter(torch.ones(freq_len))
        self.W_imag = nn.Parameter(torch.zeros(freq_len))

        # Time-domain projection: seq_len → pred_len
        self.time_proj = nn.Linear(seq_len, pred_len)
        nn.init.xavier_uniform_(self.time_proj.weight, gain=0.5)

    def forward(self, x_freq):
        """
        x_freq: (B, freq_len) complex tensor on input grid
        Returns: (B, pred_len) real tensor
        """
        with torch.amp.autocast('cuda', enabled=False):
            x_freq = x_freq.to(torch.complex64)
            W = torch.complex(self.W_real, self.W_imag)
            # Element-wise complex multiplication (circular convolution in time)
            Y_freq = x_freq * W
            # IFFT back to input time grid
            y_time = torch.fft.irfft(Y_freq, n=self.seq_len, dim=-1)
            # Project to prediction length in time domain
            y = self.time_proj(y_time.float())
        return y


class FrequencyExtrapolation(nn.Module):
    """Original top-K frequency extrapolation (from v33c)."""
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
        else:
            patch_size = self._select_patch_size()

        self.freq_len = self.seq_len // 2 + 1

        self.revin = RevIN(self.n_vars, affine=False)

        # Learnable Frequency Disentangler
        self.disentangler = FrequencyDisentangler(self.seq_len)

        # Time Branch: PatchMLP on trend
        self.time_branch = PatchMLP(
            self.seq_len, self.pred_len,
            patch_size=patch_size, d_model=d_model,
            n_layers=n_layers, dropout=dropout,
        )

        # Linear residual for trend
        self.trend_linear = nn.Linear(self.seq_len, self.pred_len)

        # Frequency Branch: FilterNet-inspired filter + FreqExtrap
        self.freq_filter = FrequencyFilter(self.seq_len, self.pred_len)
        n_freq = min(25, self.seq_len // 2 + 1)
        self.freq_extrap = FrequencyExtrapolation(
            self.seq_len, self.pred_len,
            n_freq=n_freq, d_hidden=min(d_model, 32),
        )
        self.freq_gate = nn.Parameter(torch.zeros(self.pred_len))

        # EIA: learnable trend/seasonal balance
        self.eia_beta = nn.Parameter(torch.zeros(self.pred_len))

        # Temporal Gradient Block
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

        # FFT
        x_f32 = x_ci.float()
        X_freq = torch.fft.rfft(x_f32, dim=-1)

        # Learnable frequency disentanglement
        trend_freq, seasonal_freq = self.disentangler(X_freq)

        # Trend branch: iFFT → PatchMLP + linear residual
        trend_time = torch.fft.irfft(trend_freq, n=T, dim=-1)
        y_trend_mlp = self.time_branch(trend_time)
        y_trend_res = self.trend_linear(trend_time)
        y_trend = y_trend_mlp + y_trend_res

        # Seasonal branch: FrequencyFilter (replaces ReIm) + FreqExtrap
        # FrequencyFilter: filter on input grid → IFFT → time projection
        y_filter = self.freq_filter(seasonal_freq)
        # FreqExtrap: top-K extrapolation
        seasonal_time = torch.fft.irfft(seasonal_freq, n=T, dim=-1)
        y_extrap = self.freq_extrap(seasonal_time)
        # Gated hybrid
        fg = torch.sigmoid(self.freq_gate)
        y_seasonal = fg * y_filter + (1 - fg) * y_extrap

        # Temporal gradient correction
        y_gradient = self.tgb(x_ci)

        # EIA fusion
        beta = torch.sigmoid(self.eia_beta)
        y = 2.0 * (beta * y_trend + (1 - beta) * y_seasonal) + y_gradient

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
