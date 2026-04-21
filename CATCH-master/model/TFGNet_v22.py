"""
TFGNet v22: Adaptive Multi-Scale Gradient Network

Key novelty: Instead of a single fixed decomposition (moving average),
use MULTIPLE decomposition scales and let the spectral profile of each
sample determine the mixing weights.

Motivation:
- DLinear uses a single fixed kernel_size for trend-seasonal decomposition
- But different samples have different dominant periods
- A sample with strong 24h periodicity needs different decomposition than
  one with strong 12h periodicity
- Spectral features naturally indicate which scales matter

Architecture:
  RevIN →
    For each scale k:
      Decompose_k(x) → seasonal_k, trend_k
      y_k = Linear_s_k(seasonal_k) + Linear_t_k(trend_k)

    Spectral routing: FFT(x) → amplitude → MLP → softmax weights
    y = sum(w_k * y_k) + gradient_residual
  → RevIN denorm

This is fundamentally different from v8c-v20 because the spectral
features don't modify the prediction — they SELECT which scale of
analysis is most appropriate for each sample.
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


class MultiScaleDecomposition(nn.Module):
    """Multiple decomposition scales with per-scale DLinear."""
    def __init__(self, seq_len, pred_len, kernel_sizes):
        super().__init__()
        self.n_scales = len(kernel_sizes)
        self.decomps = nn.ModuleList()
        self.linears_s = nn.ModuleList()
        self.linears_t = nn.ModuleList()

        for ks in kernel_sizes:
            padding = (ks - 1) // 2
            self.decomps.append(nn.AvgPool1d(kernel_size=ks, stride=1, padding=padding))
            self.linears_s.append(nn.Linear(seq_len, pred_len))
            self.linears_t.append(nn.Linear(seq_len, pred_len))

    def forward(self, x):
        """x: [B*C, T] → list of y_k: [B*C, H]"""
        predictions = []
        for i in range(self.n_scales):
            trend = self.decomps[i](x.unsqueeze(1)).squeeze(1)
            seasonal = x - trend
            y_k = self.linears_s[i](seasonal) + self.linears_t[i](trend)
            predictions.append(y_k)
        return torch.stack(predictions, dim=1)  # [B*C, n_scales, H]


class SpectralRouter(nn.Module):
    """Routes predictions from different scales based on spectral content."""
    def __init__(self, seq_len, n_scales, d_hidden=16):
        super().__init__()
        freq_dim = seq_len // 2 + 1
        self.router = nn.Sequential(
            nn.Linear(freq_dim, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, n_scales),
        )

    def forward(self, x):
        """x: [B*C, T] → weights: [B*C, n_scales]"""
        X = torch.fft.rfft(x.float(), dim=-1)
        amplitude = torch.abs(X)
        weights = torch.softmax(self.router(amplitude), dim=-1)
        return weights


class TemporalGradientBranch(nn.Module):
    """Lightweight gradient residual."""
    def __init__(self, seq_len, pred_len, d_hidden=16):
        super().__init__()
        grad_len = seq_len - 2
        self.conv = nn.Conv1d(2, d_hidden, kernel_size=3, padding=1)
        self.proj = nn.Linear(grad_len, pred_len)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        velocity = x[:, 1:] - x[:, :-1]
        acceleration = velocity[:, 1:] - velocity[:, :-1]
        velocity_trimmed = velocity[:, 1:]
        grad_stack = torch.stack([velocity_trimmed, acceleration], dim=1)
        enhanced = F.gelu(self.conv(grad_stack)).mean(dim=1)
        return self.proj(enhanced)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        d_hidden = getattr(configs, 'd_model', 64)
        moving_avg = getattr(configs, 'moving_avg', 49)

        kernel_sizes = [13, 25, 49]
        if self.seq_len >= 336:
            kernel_sizes = [25, 49, 97]

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))

        self.multi_scale = MultiScaleDecomposition(
            self.seq_len, self.pred_len, kernel_sizes
        )
        self.spectral_router = SpectralRouter(
            self.seq_len, len(kernel_sizes),
            d_hidden=min(d_hidden, 16),
        )
        self.gradient_branch = TemporalGradientBranch(
            self.seq_len, self.pred_len,
            d_hidden=min(d_hidden, 16),
        )
        self.grad_scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        multi_preds = self.multi_scale(x_ci)       # [B*C, n_scales, H]
        weights = self.spectral_router(x_ci)        # [B*C, n_scales]
        y_base = (multi_preds * weights.unsqueeze(-1)).sum(dim=1)  # [B*C, H]

        grad_residual = self.gradient_branch(x_ci)
        y = y_base + torch.tanh(self.grad_scale) * grad_residual

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
