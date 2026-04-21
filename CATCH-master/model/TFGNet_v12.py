"""
TFGNet v12: Multi-Scale Decomposition + Spectral Residual

Key insight: DLinear's single-scale decomposition (one kernel size) misses
patterns at other temporal scales. PatchTST/xPatch capture multi-scale patterns
via patches of different sizes. We achieve the same through multi-scale
moving average decomposition, which is simpler and more parameter-efficient.

Multi-scale decomposition with kernel sizes [13, 25, 49]:
- k=13: captures high-frequency seasonal patterns (~6-hour cycles in hourly data)
- k=25: captures medium-frequency patterns (~1-day cycles)
- k=49: captures low-frequency patterns (~2-day cycles)

Each scale has its own linear projection, and we learn to weight the scales.
Then add the proven spectral residual for frequency-domain correction.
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
    TFGNet v12: Multi-Scale Decomposition + Spectral Residual

    Uses multiple kernel sizes for series decomposition, each with its own
    linear projection. Learned scale weights combine the predictions.
    Spectral residual adds frequency-domain correction.
    """
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        d_hidden = getattr(configs, 'd_model', 64)
        dropout = getattr(configs, 'dropout', 0.1)

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))

        self.kernel_sizes = [13, 25, 49]
        self.n_scales = len(self.kernel_sizes)
        self.decompositions = nn.ModuleList(
            [SeriesDecomposition(k) for k in self.kernel_sizes]
        )
        self.linear_seasonals = nn.ModuleList(
            [nn.Linear(self.seq_len, self.pred_len) for _ in self.kernel_sizes]
        )
        self.linear_trends = nn.ModuleList(
            [nn.Linear(self.seq_len, self.pred_len) for _ in self.kernel_sizes]
        )

        self.scale_weights = nn.Parameter(torch.ones(self.n_scales) / self.n_scales)

        self.spectral_residual = SpectralResidual(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            d_hidden=d_hidden,
            dropout=dropout,
        )
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        weights = F.softmax(self.scale_weights, dim=0)

        y_base = torch.zeros(B * C, self.pred_len, device=x.device)
        for i in range(self.n_scales):
            seasonal, trend = self.decompositions[i](x_ci)
            y_s = self.linear_seasonals[i](seasonal)
            y_t = self.linear_trends[i](trend)
            y_base = y_base + weights[i] * (y_s + y_t)

        y_residual = self.spectral_residual(x_ci)
        scale = torch.tanh(self.residual_scale) * 0.5
        y = y_base + scale * y_residual

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
