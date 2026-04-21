"""
TFGNet v24: Multi-Period Routing Network (MPRN)

Key insight: DLinear maps T→H with a single flat linear layer, ignoring periodic
structure entirely. By folding the input along its dominant periods and applying
per-position cross-period prediction, we capture how each phase of a periodic
cycle evolves independently.

For period p with seq_len T:
  - Fold: [T] → [T//p, p]
  - For EACH of the p positions within the cycle independently:
    predict future values from past values at the SAME position
    weight[pos]: Linear(T//p → H//p), separate per position
  - Unfold: [H//p, p] → [H]

This captures that "3am tomorrow" is best predicted from "3am today, yesterday, ..."
independent of what happens at "4am" or "noon".

Multiple periods capture multi-scale periodicity:
  - p=24: daily cycles in hourly data
  - p=12: half-daily patterns
  - p=168: weekly cycles

Spectral routing selects which period matters most for each input sample.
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


class PeriodPredictor(nn.Module):
    """Per-position cross-period linear prediction.

    For each position within the period cycle, independently predicts
    future values from past values at the same position. Uses separate
    weights per position for maximum expressiveness.
    """
    def __init__(self, seq_len, pred_len, period):
        super().__init__()
        self.period = period
        self.pred_len = pred_len

        self.n_in = seq_len // period
        self.n_out = max(1, (pred_len + period - 1) // period)

        # Per-position weights: [period, n_in, n_out]
        self.weight = nn.Parameter(
            torch.randn(period, self.n_in, self.n_out) * (2.0 / (self.n_in + self.n_out)) ** 0.5
        )
        self.bias = nn.Parameter(torch.zeros(period, self.n_out))

    def forward(self, x):
        B, T = x.shape
        p = self.period
        n_in = self.n_in

        # Fold: [B, T] → [B, n_in, p] → [B, p, n_in]
        x_2d = x[:, :n_in * p].reshape(B, n_in, p).permute(0, 2, 1)

        # Per-position prediction: [B, p, n_in] × [p, n_in, n_out] → [B, p, n_out]
        y_2d = torch.einsum('bpn,pno->bpo', x_2d, self.weight) + self.bias.unsqueeze(0)

        # Unfold: [B, p, n_out] → [B, n_out, p] → [B, n_out*p]
        y = y_2d.permute(0, 2, 1).reshape(B, -1)
        return y[:, :self.pred_len]


class TemporalGradientBranch(nn.Module):
    """Temporal gradient features for shape-aware correction (GFMixer-inspired)."""
    def __init__(self, seq_len, pred_len, d_hidden=32):
        super().__init__()
        grad_len = seq_len - 2
        self.conv_enhance = nn.Conv1d(2, d_hidden, kernel_size=3, padding=1)
        self.proj = nn.Linear(grad_len, pred_len)
        nn.init.zeros_(self.proj.bias)
        nn.init.xavier_uniform_(self.proj.weight, gain=0.1)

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

        moving_avg = getattr(configs, 'moving_avg', 49)
        d_hidden = getattr(configs, 'd_model', 64)

        # Normalization
        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))

        # Decomposition
        self.decomposition = SeriesDecomposition(kernel_size=moving_avg)

        # Candidate periods
        self.candidate_periods = self._get_candidate_periods()
        self.n_periods = len(self.candidate_periods)

        # Period-specific predictors for seasonal
        self.period_predictors = nn.ModuleList([
            PeriodPredictor(self.seq_len, self.pred_len, p)
            for p in self.candidate_periods
        ])

        # Spectral router
        freq_dim = self.seq_len // 2 + 1
        self.router = nn.Sequential(
            nn.Linear(freq_dim, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, self.n_periods),
        )

        # Trend prediction
        self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

        # Gradient residual
        self.gradient_branch = TemporalGradientBranch(
            self.seq_len, self.pred_len, d_hidden=min(d_hidden, 32)
        )
        self.grad_scale = nn.Parameter(torch.tensor(0.0))

    def _get_candidate_periods(self):
        T = self.seq_len
        all_periods = [6, 8, 12, 16, 24, 32, 48, 96, 168, 336]
        candidates = [p for p in all_periods if p < T and T // p >= 2]
        if len(candidates) > 8:
            candidates = candidates[:8]
        if not candidates:
            candidates = [max(2, T // 4)]
        return candidates

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        seasonal, trend = self.decomposition(x_ci)

        # Spectral routing
        X_f = torch.fft.rfft(seasonal.float(), dim=-1)
        spec_magnitude = X_f.abs()
        routing_weights = F.softmax(self.router(spec_magnitude), dim=-1)  # [B*C, n_periods]

        # Multi-period seasonal prediction
        period_preds = torch.stack([
            pred(seasonal) for pred in self.period_predictors
        ], dim=-1)  # [B*C, H, n_periods]
        y_seasonal = (period_preds * routing_weights.unsqueeze(1)).sum(dim=-1)

        # Trend
        y_trend = self.linear_trend(trend)

        # Gradient residual
        y_grad = self.gradient_branch(x_ci)

        y = y_seasonal + y_trend + torch.tanh(self.grad_scale) * y_grad

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
