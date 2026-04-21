"""
TFGNet v19: Dual-Branch Adaptive Fusion (Time + Frequency)

The core architecture that realizes the project's original goal:
time-domain and frequency-domain branches with complementary adaptive fusion.

Key novelty: An input-dependent gate decides how much to trust each branch,
based on the spectral energy distribution of the input. Inputs with strong
periodic structure → favor frequency branch. Noise-dominated inputs → favor
temporal (DLinear) branch.

Architecture:
  RevIN →
    Time Branch: Decompose → Linear(seasonal, T→H) + Linear(trend, T→H)
    Freq Branch: ContextualFilter → Linear(T→H)
    Gate: FFT → |amplitude| → MLP → sigmoid → α
    Output: α * y_time + (1-α) * y_freq
  → RevIN denorm

This differs from v8c (where spectral is a fixed-weight residual):
1. True parallel branches (not residual correction)
2. Adaptive per-sample fusion (not fixed scaling)
3. Spectral branch operates on full signal with learnable filtering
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


class ContextualFrequencyFilter(nn.Module):
    """Input-dependent frequency filter (FilterNet-inspired)."""
    def __init__(self, seq_len, d_hidden=32):
        super().__init__()
        freq_dim = seq_len // 2 + 1
        self.filter_net = nn.Sequential(
            nn.Linear(freq_dim, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, freq_dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        X = torch.fft.rfft(x.float(), dim=-1)
        amplitude = torch.abs(X)
        H = self.filter_net(amplitude)
        X_filtered = X * H
        return torch.fft.irfft(X_filtered, n=x.shape[-1], dim=-1).to(x.dtype)


class SpectralGate(nn.Module):
    """Computes per-sample fusion weight from spectral energy distribution."""
    def __init__(self, seq_len, d_hidden=16):
        super().__init__()
        freq_dim = seq_len // 2 + 1
        self.gate = nn.Sequential(
            nn.Linear(freq_dim, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, 1),
        )
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, x):
        X = torch.fft.rfft(x.float(), dim=-1)
        spectral_energy = torch.abs(X)
        alpha = torch.sigmoid(self.gate(spectral_energy))
        return alpha


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        d_hidden = getattr(configs, 'd_model', 64)
        moving_avg = getattr(configs, 'moving_avg', 49)

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))

        # Time branch: decomposition + linear
        self.decomposition = SeriesDecomposition(kernel_size=moving_avg)
        self.linear_seasonal = nn.Linear(self.seq_len, self.pred_len)
        self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

        # Freq branch: contextual filter + linear
        self.freq_filter = ContextualFrequencyFilter(
            self.seq_len, d_hidden=min(d_hidden, 32)
        )
        self.linear_freq = nn.Linear(self.seq_len, self.pred_len)

        # Adaptive fusion gate
        self.gate = SpectralGate(self.seq_len, d_hidden=16)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        # Time branch
        seasonal, trend = self.decomposition(x_ci)
        y_time = self.linear_seasonal(seasonal) + self.linear_trend(trend)

        # Freq branch
        x_filtered = self.freq_filter(x_ci)
        y_freq = self.linear_freq(x_filtered)

        # Adaptive fusion
        alpha = self.gate(x_ci)  # [B*C, 1]
        y = alpha * y_time + (1.0 - alpha) * y_freq

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
