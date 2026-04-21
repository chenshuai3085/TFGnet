"""
TFGNet v16: Gated DLinear + Spectral Residual

Key insight: DLinear's weakness is that it applies the SAME linear map
regardless of input pattern. PatchTST uses attention for input-dependent
processing; we use Gated Linear Units (GLU) — much cheaper.

GLU: y = sigmoid(W1*x) ⊙ (W2*x)
- Input-dependent gating: each output position selectively passes features
- Nonlinear capacity without attention cost
- 2x DLinear parameters but still very lightweight

Architecture:
  RevIN → Decompose →
  Seasonal: GLU(T → H) = sigmoid(W1_s * seasonal) ⊙ (W2_s * seasonal)
  Trend: GLU(T → H) = sigmoid(W1_t * trend) ⊙ (W2_t * trend)
  + Spectral residual (proven additive correction)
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


class GatedLinear(nn.Module):
    """GLU-based temporal mapping: y = sigmoid(W1*x) ⊙ (W2*x)"""
    def __init__(self, in_features, out_features):
        super().__init__()
        self.gate = nn.Linear(in_features, out_features)
        self.value = nn.Linear(in_features, out_features)

    def forward(self, x):
        return torch.sigmoid(self.gate(x)) * self.value(x)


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
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        d_hidden = getattr(configs, 'd_model', 64)
        dropout = getattr(configs, 'dropout', 0.1)
        moving_avg = getattr(configs, 'moving_avg', 49)

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))
        self.decomposition = SeriesDecomposition(kernel_size=moving_avg)

        self.gated_seasonal = GatedLinear(self.seq_len, self.pred_len)
        self.gated_trend = GatedLinear(self.seq_len, self.pred_len)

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

        seasonal, trend = self.decomposition(x_ci)
        y_base = self.gated_seasonal(seasonal) + self.gated_trend(trend)

        y_residual = self.spectral_residual(x_ci)
        scale = torch.tanh(self.residual_scale) * 0.5
        y = y_base + scale * y_residual

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
