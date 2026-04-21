"""
TFGNet v8e: DLinear + Learnable Spectral Filter (FilterNet-inspired)

Key difference from v8c: instead of mapping FFT features directly to prediction
via MLP (freq→pred), we apply a learnable complex filter in frequency domain
and then project back to time domain before prediction (freq→time→pred).

This preserves temporal structure and enables the model to learn which
frequency components to amplify/attenuate/phase-shift for better prediction.

Architecture:
  Input [B, T, C] → RevIN → Channel-independent [B*C, T]
  → DLinear base: decompose → linear_seasonal + linear_trend → y_base
  → Spectral filter residual:
      FFT → learnable complex filter → IFFT → Linear → y_filtered
  → Output: y_base + scale * y_filtered → RevIN denorm

Compared to v8c (FFT→MLP→pred):
- Preserves temporal structure by going back to time domain
- Complex filter naturally handles amplitude AND phase
- Final linear projection is like DLinear on a filtered version of the input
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


class SpectralFilterResidual(nn.Module):
    """
    Learnable complex-valued spectral filter + time-domain projection.

    1. FFT → complex spectrum
    2. Apply learnable complex filter (amplitude + phase modification)
    3. IFFT → filtered time-domain signal
    4. Linear projection → prediction
    """
    def __init__(self, seq_len, pred_len, n_filters=3, dropout=0.1):
        super().__init__()
        freq_dim = seq_len // 2 + 1
        self.seq_len = seq_len
        self.n_filters = n_filters

        self.filter_real = nn.Parameter(torch.randn(n_filters, freq_dim) * 0.02)
        self.filter_imag = nn.Parameter(torch.randn(n_filters, freq_dim) * 0.02)

        self.fc = nn.Sequential(
            nn.Linear(seq_len * n_filters, seq_len),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(seq_len, pred_len),
        )

    def forward(self, x):
        X = torch.fft.rfft(x.float(), dim=-1)  # [B*C, freq_dim]

        filtered_signals = []
        for i in range(self.n_filters):
            filt = torch.complex(self.filter_real[i], self.filter_imag[i])
            X_filtered = X * filt
            x_filtered = torch.fft.irfft(X_filtered, n=self.seq_len, dim=-1)
            filtered_signals.append(x_filtered)

        feat = torch.cat(filtered_signals, dim=-1)  # [B*C, seq_len * n_filters]
        return self.fc(feat)


class Model(nn.Module):
    """
    TFGNet v8e: DLinear + Spectral Filter Residual

    FilterNet-inspired approach: learn to filter in frequency domain,
    then predict from the filtered time-domain signal.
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

        self.linear_seasonal = nn.Linear(self.seq_len, self.pred_len)
        self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

        n_filters = max(1, getattr(configs, 'n_heads', 2))
        self.spectral_filter = SpectralFilterResidual(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            n_filters=n_filters,
            dropout=configs.dropout,
        )

        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        seasonal, trend = self.decomposition(x_ci)
        y_base = self.linear_seasonal(seasonal) + self.linear_trend(trend)

        y_filtered = self.spectral_filter(x_ci)

        scale = torch.tanh(self.residual_scale) * 0.5
        y = y_base + scale * y_filtered

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
