"""
TFGNet v20b: Contextual Filter + Spectral FiLM

Combines v18's contextual frequency filtering (FilterNet-inspired) with
v20's spectral FiLM modulation. The filter preprocesses the seasonal
component to enhance relevant frequencies before linear projection, and
the FiLM module adapts the prediction per-sample based on spectral content.

Architecture:
  RevIN → Decompose →
    seasonal_filtered = ContextualFilter(seasonal)
    y_base = Linear(seasonal_filtered, T→H) + Linear(trend, T→H)
    FFT(x) → |amplitude| → MLP → (gamma, beta)
    y = gamma * y_base + beta
  → RevIN denorm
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


class SpectralFiLM(nn.Module):
    def __init__(self, seq_len, pred_len, d_hidden=32):
        super().__init__()
        freq_dim = seq_len // 2 + 1
        self.film_net = nn.Sequential(
            nn.Linear(freq_dim, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, pred_len * 2),
        )
        nn.init.zeros_(self.film_net[-1].weight)
        nn.init.zeros_(self.film_net[-1].bias)

    def forward(self, x):
        X = torch.fft.rfft(x.float(), dim=-1)
        amplitude = torch.abs(X)
        params = self.film_net(amplitude)
        gamma, beta = params.chunk(2, dim=-1)
        gamma = 1.0 + 0.5 * torch.tanh(gamma)
        beta = 0.1 * torch.tanh(beta)
        return gamma, beta


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        d_hidden = getattr(configs, 'd_model', 64)
        moving_avg = getattr(configs, 'moving_avg', 49)

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))
        self.decomposition = SeriesDecomposition(kernel_size=moving_avg)

        self.freq_filter = ContextualFrequencyFilter(
            self.seq_len, d_hidden=min(d_hidden, 32)
        )
        self.linear_seasonal = nn.Linear(self.seq_len, self.pred_len)
        self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

        self.spectral_film = SpectralFiLM(
            self.seq_len, self.pred_len,
            d_hidden=min(d_hidden, 32),
        )

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        seasonal, trend = self.decomposition(x_ci)

        seasonal_filtered = self.freq_filter(seasonal)
        y_base = self.linear_seasonal(seasonal_filtered) + self.linear_trend(trend)

        gamma, beta = self.spectral_film(x_ci)
        y = gamma * y_base + beta

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
