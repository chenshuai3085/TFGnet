"""
TFGNet v8c: Frequency-Enhanced DLinear with Learnable Spectral Residual

Motivation: DLinear (per-channel linear) is hard to beat on small datasets.
Rather than replacing it with a complex transformer, ENHANCE it with:
1. A frequency-domain residual that captures periodic patterns DLinear misses
2. A learnable spectral filter that identifies important frequencies
3. Keep everything channel-independent and lightweight

Architecture:
  Input [B, T, C] → RevIN norm → Channel-independent [B*C, T]
  → Base: DLinear(seasonal) + DLinear(trend) → y_base [B*C, H]
  → Residual: FFT → learnable freq filter → MLP → y_residual [B*C, H]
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
        # x: [B*C, T]
        trend = self.avg(x.unsqueeze(1)).squeeze(1)  # [B*C, T]
        seasonal = x - trend
        return seasonal, trend


class SpectralResidual(nn.Module):
    """
    Learnable frequency-domain processing that captures patterns DLinear misses.

    1. FFT → amplitude spectrum
    2. Learnable frequency importance weights (which frequencies matter)
    3. Complex-valued spectral mapping (input freq → output time)
    """
    def __init__(self, seq_len, pred_len, d_hidden=64, dropout=0.1):
        super().__init__()
        freq_dim = seq_len // 2 + 1
        self.freq_dim = freq_dim

        # Learnable frequency importance (soft mask)
        self.freq_importance = nn.Parameter(torch.ones(freq_dim))

        # Map from frequency domain to prediction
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
        """x: [B*C, T] → residual [B*C, H]"""
        X = torch.fft.rfft(x.float(), dim=-1)  # [B*C, freq_dim]

        # Apply learnable frequency importance
        importance = torch.sigmoid(self.freq_importance)
        X_weighted = X * importance

        feat = torch.cat([X_weighted.real, X_weighted.imag], dim=-1)
        return self.freq_mlp(feat)


class Model(nn.Module):
    """
    TFGNet v8c: Frequency-Enhanced DLinear

    DLinear base + spectral residual correction.
    Extremely lightweight, channel-independent.
    """
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))
        self.decomposition = SeriesDecomposition(
            kernel_size=getattr(configs, 'moving_avg', 25)
        )

        # DLinear base
        self.linear_seasonal = nn.Linear(self.seq_len, self.pred_len)
        self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

        # Spectral residual
        d_hidden = getattr(configs, 'd_model', 64)
        self.spectral_residual = SpectralResidual(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            d_hidden=d_hidden,
            dropout=configs.dropout,
        )

        # Learned scale for residual
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        # DLinear base prediction
        seasonal, trend = self.decomposition(x_ci)
        y_base = self.linear_seasonal(seasonal) + self.linear_trend(trend)

        # Spectral residual
        y_residual = self.spectral_residual(x_ci)

        # Combine
        scale = torch.tanh(self.residual_scale) * 0.5  # [-0.5, 0.5]
        y = y_base + scale * y_residual

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
