"""
TFGNet v10c: Spectral-Modulated DLinear (FiLM-style)

Key insight: Instead of adding a spectral residual to DLinear's output,
use spectral features to MODULATE the prediction via FiLM conditioning.

- gamma(x): Frequency-derived scaling — amplify/suppress per time step
- beta(x): Frequency-derived shift — additive correction

y = (1 + gamma) * y_base + beta

This is more stable and expressive than additive residual because:
1. Multiplicative scaling can capture frequency-dependent confidence
2. Spectral features inform HOW MUCH to trust the linear prediction
3. FiLM conditioning is proven in StyleGAN, image synthesis, and NLP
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


class SpectralModulation(nn.Module):
    """
    FiLM-style modulation from spectral features.
    Produces gamma (scale) and beta (shift) for conditioning the base prediction.
    """
    def __init__(self, seq_len, pred_len, d_hidden=64, dropout=0.1):
        super().__init__()
        freq_dim = seq_len // 2 + 1
        self.freq_importance = nn.Parameter(torch.ones(freq_dim))

        self.shared_encoder = nn.Sequential(
            nn.Linear(freq_dim * 2, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gamma_head = nn.Sequential(
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, pred_len),
        )
        self.beta_head = nn.Sequential(
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, pred_len),
        )

        nn.init.zeros_(self.gamma_head[-1].weight)
        nn.init.zeros_(self.gamma_head[-1].bias)
        nn.init.zeros_(self.beta_head[-1].weight)
        nn.init.zeros_(self.beta_head[-1].bias)

    def forward(self, x):
        """x: [B*C, T] -> gamma [B*C, H], beta [B*C, H]"""
        X = torch.fft.rfft(x.float(), dim=-1)
        importance = torch.sigmoid(self.freq_importance)
        X_weighted = X * importance
        feat = torch.cat([X_weighted.real, X_weighted.imag], dim=-1)

        h = self.shared_encoder(feat)
        gamma = self.gamma_head(h)
        beta = self.beta_head(h)
        return gamma, beta


class Model(nn.Module):
    """
    TFGNet v10c: Spectral-Modulated DLinear

    DLinear base prediction, modulated by FiLM conditioning from spectral features.
    y = (1 + tanh(gamma)) * y_base + scale * beta
    """
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        d_hidden = getattr(configs, 'd_model', 64)
        dropout = getattr(configs, 'dropout', 0.1)
        moving_avg = getattr(configs, 'moving_avg', 25)

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))
        self.decomposition = SeriesDecomposition(kernel_size=moving_avg)

        self.linear_seasonal = nn.Linear(self.seq_len, self.pred_len)
        self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

        self.spectral_mod = SpectralModulation(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            d_hidden=d_hidden,
            dropout=dropout,
        )

        self.beta_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        seasonal, trend = self.decomposition(x_ci)
        y_base = self.linear_seasonal(seasonal) + self.linear_trend(trend)

        gamma, beta = self.spectral_mod(x_ci)

        y = (1 + torch.tanh(gamma) * 0.3) * y_base + torch.tanh(self.beta_scale) * beta

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
