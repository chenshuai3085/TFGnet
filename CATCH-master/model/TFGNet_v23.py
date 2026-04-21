"""
TFGNet v23: Prototype-Gradient Network

Combines the two most promising augmentations to DLinear:

1. **Spectral Prototype Routing** (from v17, best screening result):
   - K learnable spectral prototypes + K prediction templates
   - Input matched to prototypes via spectral similarity
   - Weighted combination of templates for seasonal prediction
   - Provides input-dependent multi-modal prediction

2. **Temporal Gradient Residual** (from v21, inspired by GFMixer):
   - 1st/2nd order temporal differences capture shape patterns
   - Conv feature enhancement + projection to horizon
   - Additive residual for shape correction

Why this combination works:
- Prototypes capture WHAT periodic pattern is present → select prediction mode
- Gradients capture HOW the pattern is evolving → fine-tune prediction
- DLinear trend handles the linear mapping baseline
- Each component addresses a different weakness of vanilla DLinear

Architecture:
  RevIN → Decompose →
    Seasonal: FFT → prototype matching → weighted template prediction + linear fallback
    Trend: Linear(T → H)
    Gradient: diff(x), diff2(x) → Conv → project → residual
    y = y_seasonal + y_trend + scale * grad_residual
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


class SpectralPrototypePredictor(nn.Module):
    """Spectral prototype matching for input-dependent seasonal prediction."""
    def __init__(self, seq_len, pred_len, n_prototypes=8, temperature=1.0):
        super().__init__()
        freq_dim = seq_len // 2 + 1
        self.temperature = temperature

        self.prototypes = nn.Parameter(torch.randn(n_prototypes, freq_dim * 2) * 0.1)
        self.templates = nn.Parameter(torch.randn(n_prototypes, pred_len) * 0.01)
        self.linear_fallback = nn.Linear(seq_len, pred_len)

    def forward(self, seasonal):
        X = torch.fft.rfft(seasonal.float(), dim=-1)
        spectral_feat = torch.cat([X.real, X.imag], dim=-1)

        sim = F.cosine_similarity(
            spectral_feat.unsqueeze(1),
            self.prototypes.unsqueeze(0),
            dim=-1,
        )
        weights = F.softmax(sim / self.temperature, dim=-1)
        y_proto = torch.matmul(weights, self.templates)
        y_linear = self.linear_fallback(seasonal)

        return y_linear + y_proto


class TemporalGradientBranch(nn.Module):
    """Temporal gradient features for shape-aware residual correction."""
    def __init__(self, seq_len, pred_len, d_hidden=32):
        super().__init__()
        grad_len = seq_len - 2
        self.conv_enhance = nn.Conv1d(2, d_hidden, kernel_size=3, padding=1)
        self.proj = nn.Linear(grad_len, pred_len)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        velocity = x[:, 1:] - x[:, :-1]
        acceleration = velocity[:, 1:] - velocity[:, :-1]
        velocity_trimmed = velocity[:, 1:]
        grad_stack = torch.stack([velocity_trimmed, acceleration], dim=1)
        enhanced = F.gelu(self.conv_enhance(grad_stack)).mean(dim=1)
        return self.proj(enhanced)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        d_hidden = getattr(configs, 'd_model', 64)
        moving_avg = getattr(configs, 'moving_avg', 49)
        n_prototypes = getattr(configs, 'n_heads', 8)

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))
        self.decomposition = SeriesDecomposition(kernel_size=moving_avg)

        self.prototype_seasonal = SpectralPrototypePredictor(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            n_prototypes=n_prototypes,
        )
        self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

        self.gradient_branch = TemporalGradientBranch(
            self.seq_len, self.pred_len,
            d_hidden=min(d_hidden, 32),
        )
        self.grad_scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        seasonal, trend = self.decomposition(x_ci)
        y_seasonal = self.prototype_seasonal(seasonal)
        y_trend = self.linear_trend(trend)
        y_base = y_seasonal + y_trend

        grad_residual = self.gradient_branch(x_ci)
        y = y_base + torch.tanh(self.grad_scale) * grad_residual

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
