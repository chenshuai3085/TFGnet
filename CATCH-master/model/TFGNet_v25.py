"""
TFGNet v25: Spectral Extrapolation Network (SEN)

Mathematically principled prediction: instead of learning a flat linear mapping
(DLinear), extrapolate the input's frequency-domain representation to future time
steps using the Fourier series formula:

  y(t) = (1/T) Σ_f w_f * a_f * Re(X_f * exp(i(2πft/T + φ_f)))

where X_f is the input's FFT, and we learn:
  - w_f: frequency importance weights (soft top-k selection)
  - a_f: amplitude modulation (account for changing signal strength)
  - φ_f: phase correction (account for non-stationarity)

For perfectly periodic signals, this is EXACT with w_f=1, a_f=1, φ_f=0.
The learnable corrections handle real-world non-idealities.

Architecture:
  RevIN → Decompose →
    Seasonal: FFT → spectral extrapolation with learned corrections → y_seasonal
    Trend: Linear(T → H)
    Gradient: velocity + acceleration → Conv → project → residual
    y = y_seasonal + y_trend + scale * grad_residual
  → RevIN denorm

Key properties:
  - Extremely lightweight: only 3*freq_dim learnable params for spectral predictor
  - Theoretically motivated: exact for periodic signals
  - Frequency-aware: naturally preserves spectral integrity
  - Complementary: trend handles non-periodic, spectral handles periodic
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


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


class SpectralExtrapolator(nn.Module):
    """Extrapolate time series using learnable spectral corrections.

    Given FFT of input, predicts future values by evaluating the modified
    Fourier series at future time steps.
    """
    def __init__(self, seq_len, pred_len):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        freq_dim = seq_len // 2 + 1
        self.freq_dim = freq_dim

        # Learnable corrections
        self.freq_importance = nn.Parameter(torch.zeros(freq_dim))  # sigmoid → [0, 1]
        self.amp_scale = nn.Parameter(torch.zeros(freq_dim))  # sigmoid*2 → [0, 2]
        self.phase_shift = nn.Parameter(torch.zeros(freq_dim))

        # Pre-compute the extrapolation basis (future time indices)
        # t_pred[h] = seq_len + h for h in [0, pred_len)
        t_pred = torch.arange(seq_len, seq_len + pred_len).float()
        freqs = torch.arange(freq_dim).float() / seq_len
        # Phase matrix: [freq_dim, pred_len]
        phases = 2 * math.pi * freqs.unsqueeze(1) * t_pred.unsqueeze(0)
        self.register_buffer('basis_phases', phases)

        # Reconstruction weights (conjugate symmetry: interior freqs count double)
        weights = torch.ones(freq_dim) * 2.0
        weights[0] = 1.0
        if seq_len % 2 == 0:
            weights[-1] = 1.0
        self.register_buffer('recon_weights', weights)

        # Fallback linear for non-periodic residual
        self.linear_residual = nn.Linear(seq_len, pred_len)

    def forward(self, x):
        # x: [B, T] (seasonal component)
        B, T = x.shape

        # FFT
        X_f = torch.fft.rfft(x.float(), dim=-1)  # [B, freq_dim], complex

        # Apply learnable corrections
        importance = torch.sigmoid(self.freq_importance)  # [freq_dim]
        amp = torch.sigmoid(self.amp_scale) * 2.0  # [0, 2]
        phase = self.phase_shift

        # Modified spectrum
        correction = importance * amp * torch.exp(1j * phase)
        X_f_mod = X_f * correction.unsqueeze(0)  # [B, freq_dim]

        # Extrapolate via Fourier series evaluation at future times
        # basis: e^{i * phases} where phases = 2π * f * t / T
        basis = torch.exp(1j * self.basis_phases)  # [freq_dim, pred_len]

        # Weighted reconstruction
        X_f_weighted = X_f_mod * self.recon_weights.unsqueeze(0)  # [B, freq_dim]
        y_spectral = torch.real(torch.matmul(X_f_weighted, basis)) / T  # [B, pred_len]

        # Linear residual for non-periodic component
        y_linear = self.linear_residual(x)

        return y_spectral + y_linear


class TemporalGradientBranch(nn.Module):
    """Temporal gradient features for shape-aware correction."""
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

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))
        self.decomposition = SeriesDecomposition(kernel_size=moving_avg)

        # Seasonal: spectral extrapolation
        self.spectral_seasonal = SpectralExtrapolator(self.seq_len, self.pred_len)

        # Trend: linear
        self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

        # Gradient residual
        self.gradient_branch = TemporalGradientBranch(
            self.seq_len, self.pred_len, d_hidden=min(d_hidden, 32)
        )
        self.grad_scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        seasonal, trend = self.decomposition(x_ci)

        # Seasonal prediction via spectral extrapolation
        y_seasonal = self.spectral_seasonal(seasonal)

        # Trend prediction via linear
        y_trend = self.linear_trend(trend)

        # Gradient residual
        y_grad = self.gradient_branch(x_ci)

        y = y_seasonal + y_trend + torch.tanh(self.grad_scale) * y_grad

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
