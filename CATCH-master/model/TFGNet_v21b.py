"""
TFGNet v21b: Gradient-Only DLinear (ablation of v21)

Same as v21 but WITHOUT spectral FiLM modulation.
This isolates the contribution of temporal gradients.

Architecture:
  RevIN → Decompose →
    y_base = Linear_s(seasonal) + Linear_t(trend)
    grad_residual = GradientBranch(x)
    y = y_base + scale * grad_residual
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


class TemporalGradientBranch(nn.Module):
    """Temporal gradient features: velocity + acceleration → project to horizon."""
    def __init__(self, seq_len, pred_len, d_hidden=32):
        super().__init__()
        grad_len = seq_len - 2

        self.conv_enhance = nn.Conv1d(2, d_hidden, kernel_size=3, padding=1)
        self.temporal_proj = nn.Linear(grad_len, pred_len)

        nn.init.xavier_uniform_(self.temporal_proj.weight)
        nn.init.zeros_(self.temporal_proj.bias)

    def forward(self, x):
        velocity = x[:, 1:] - x[:, :-1]
        acceleration = velocity[:, 1:] - velocity[:, :-1]
        velocity_trimmed = velocity[:, 1:]

        grad_stack = torch.stack([velocity_trimmed, acceleration], dim=1)
        enhanced = F.gelu(self.conv_enhance(grad_stack))
        fused = enhanced.mean(dim=1)
        return self.temporal_proj(fused)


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

        self.linear_seasonal = nn.Linear(self.seq_len, self.pred_len)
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
        y_base = self.linear_seasonal(seasonal) + self.linear_trend(trend)

        grad_residual = self.gradient_branch(x_ci)
        y = y_base + torch.tanh(self.grad_scale) * grad_residual

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
