"""
TFGNet v8d: Multi-Scale DLinear + Spectral Residual

Evolution of v8c. Key improvement: multi-scale series decomposition.
Instead of a single moving average kernel, use multiple kernel sizes
(13, 25, 49) corresponding to different time scales (half-day, day, two-day
for hourly data). Each scale has its own DLinear, combined with learnable
weights. This captures multi-resolution patterns without adding complexity
like attention or convolution.

Architecture:
  Input [B, T, C] → RevIN → Channel-independent [B*C, T]
  → Multi-scale DLinear:
      Scale k=13: decompose → DLinear(seasonal) + DLinear(trend) → y_k13
      Scale k=25: decompose → DLinear(seasonal) + DLinear(trend) → y_k25
      Scale k=49: decompose → DLinear(seasonal) + DLinear(trend) → y_k49
      → Adaptive: softmax(weights) · [y_k13, y_k25, y_k49] → y_base
  → Spectral residual: FFT → importance → MLP → y_residual
  → Output: y_base + scale * y_residual → RevIN denorm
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
    TFGNet v8d: Multi-Scale DLinear + Spectral Residual

    Uses 3 decomposition scales to capture multi-resolution patterns.
    Each scale has independent DLinear layers for seasonal and trend.
    Predictions are combined with learnable softmax weights.
    Spectral residual provides frequency-domain correction.
    """
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))

        kernel_sizes = [13, 25, 49]
        self.n_scales = len(kernel_sizes)
        self.decompositions = nn.ModuleList([
            SeriesDecomposition(k) for k in kernel_sizes
        ])
        self.linear_seasonals = nn.ModuleList([
            nn.Linear(self.seq_len, self.pred_len) for _ in kernel_sizes
        ])
        self.linear_trends = nn.ModuleList([
            nn.Linear(self.seq_len, self.pred_len) for _ in kernel_sizes
        ])

        self.scale_weights = nn.Parameter(torch.ones(self.n_scales) / self.n_scales)

        d_hidden = getattr(configs, 'd_model', 64)
        self.spectral_residual = SpectralResidual(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            d_hidden=d_hidden,
            dropout=configs.dropout,
        )
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        w = torch.softmax(self.scale_weights, dim=0)
        y_base = torch.zeros(B * C, self.pred_len, device=x_ci.device)
        for i in range(self.n_scales):
            seasonal, trend = self.decompositions[i](x_ci)
            y_i = self.linear_seasonals[i](seasonal) + self.linear_trends[i](trend)
            y_base = y_base + w[i] * y_i

        y_residual = self.spectral_residual(x_ci)
        scale = torch.tanh(self.residual_scale) * 0.5
        y = y_base + scale * y_residual

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
