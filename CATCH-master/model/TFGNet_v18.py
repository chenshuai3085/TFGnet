"""
TFGNet v18: Frequency-Filtered DLinear

Inspired by FilterNet (NeurIPS 2024): instead of predicting directly from
frequency features (like our SpectralResidual in v8c), use learnable frequency
filters to PREPROCESS the input before linear prediction.

Key insight: FilterNet shows that Y[k] = X[k] * H[k] (frequency filtering)
can replace both attention and linear mappings. We combine this with DLinear's
decomposition for a principled architecture:

  RevIN → Decompose →
    Seasonal: FFT → learnable filter → IFFT → Linear(T→H)
    Trend: Linear(T→H)
  → RevIN denorm

Two filter types:
- Plain: H is a fixed learnable parameter (amplitude scaling per frequency)
- Contextual: H = f(|FFT(x)|) adapts to input spectrum (like FilterNet's TexFilter)

Advantages over v8c's SpectralResidual:
1. Filter in freq domain, predict in time domain (more principled)
2. Much fewer parameters (~50 for filter vs ~6K for spectral MLP)
3. No need for residual_scale hyperparameter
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


class PlainFrequencyFilter(nn.Module):
    """Learnable frequency filter with amplitude scaling per frequency bin."""
    def __init__(self, seq_len):
        super().__init__()
        freq_dim = seq_len // 2 + 1
        self.filter_weight = nn.Parameter(torch.ones(freq_dim))

    def forward(self, x):
        X = torch.fft.rfft(x.float(), dim=-1)
        H = torch.sigmoid(self.filter_weight)
        X_filtered = X * H
        return torch.fft.irfft(X_filtered, n=x.shape[-1], dim=-1).to(x.dtype)


class ContextualFrequencyFilter(nn.Module):
    """Input-dependent frequency filter that adapts to the spectrum of each input."""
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


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        d_hidden = getattr(configs, 'd_model', 64)
        dropout = getattr(configs, 'dropout', 0.1)
        moving_avg = getattr(configs, 'moving_avg', 49)
        filter_type = getattr(configs, 'filter_type', 'contextual')

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))
        self.decomposition = SeriesDecomposition(kernel_size=moving_avg)

        if filter_type == 'plain':
            self.freq_filter = PlainFrequencyFilter(self.seq_len)
        else:
            self.freq_filter = ContextualFrequencyFilter(
                self.seq_len, d_hidden=min(d_hidden, 32)
            )

        self.linear_seasonal = nn.Linear(self.seq_len, self.pred_len)
        self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        seasonal, trend = self.decomposition(x_ci)

        seasonal_filtered = self.freq_filter(seasonal)
        y_seasonal = self.linear_seasonal(seasonal_filtered)
        y_trend = self.linear_trend(trend)
        y = y_seasonal + y_trend

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
