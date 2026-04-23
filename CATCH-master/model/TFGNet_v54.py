"""
TFGNet v54: Simple Trend + Freq Seasonal

Simplify trend to just linear projection (like DLinear's trend branch).
Remove PatchMLP overhead for trend — trends are smooth and don't need
complex modeling. Let the freq branch handle all the complexity.

Changes from v53:
1. Trend branch = single Linear(seq_len → pred_len), no PatchMLP
2. Seasonal branch = Hybrid freq (ReIm + FreqExtrap) — unchanged
3. TGB operates on full input as before
4. EIA fusion with 2x multiplier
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


class MovingAvgDecomp(nn.Module):
    """Symmetric moving average decomposition (same as DLinear)."""
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        pad_l = (kernel_size - 1) // 2
        pad_r = kernel_size - 1 - pad_l
        self.pad = (pad_l, pad_r)
        kernel = torch.ones(1, 1, kernel_size) / kernel_size
        self.register_buffer('kernel', kernel)

    def forward(self, x):
        x_3d = x.unsqueeze(1)
        x_pad = F.pad(x_3d, self.pad, mode='replicate')
        trend = F.conv1d(x_pad, self.kernel, padding=0).squeeze(1)
        seasonal = x - trend
        return trend, seasonal


class ReImBlock(nn.Module):
    """Process real and imaginary parts with shared MLP weights."""
    def __init__(self, freq_in, freq_out, d_hidden=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(freq_in, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, freq_out),
        )
        nn.init.xavier_uniform_(self.mlp[0].weight, gain=0.5)
        nn.init.xavier_uniform_(self.mlp[2].weight, gain=0.1)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, x_complex):
        with torch.amp.autocast('cuda', enabled=False):
            real_out = self.mlp(x_complex.real.float())
            imag_out = self.mlp(x_complex.imag.float())
        return torch.complex(real_out, imag_out)


class FrequencyExtrapolation(nn.Module):
    """Top-K frequency extrapolation (from v33c)."""
    def __init__(self, seq_len, pred_len, n_freq=25, d_hidden=32):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        freq_in = seq_len // 2 + 1
        self.n_freq = min(n_freq, freq_in)
        total_len = seq_len + pred_len
        self.target_freq = total_len // 2 + 1
        in_dim = self.n_freq * 2
        out_dim = self.target_freq * 2
        self.freq_net = nn.Sequential(
            nn.Linear(in_dim, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, out_dim),
        )
        nn.init.xavier_uniform_(self.freq_net[0].weight, gain=0.5)
        nn.init.xavier_uniform_(self.freq_net[2].weight, gain=0.1)
        nn.init.zeros_(self.freq_net[2].bias)

    def forward(self, x):
        x_f32 = x.float()
        X_f = torch.fft.rfft(x_f32, dim=-1)
        X_low = X_f[:, :self.n_freq]
        x_ri = torch.cat([X_low.real, X_low.imag], dim=-1)
        with torch.amp.autocast('cuda', enabled=False):
            y_ri = self.freq_net(x_ri.float())
        Y_real = y_ri[:, :self.target_freq]
        Y_imag = y_ri[:, self.target_freq:]
        Y_f = torch.complex(Y_real, Y_imag)
        total_len = self.seq_len + self.pred_len
        y_full = torch.fft.irfft(Y_f, n=total_len, dim=-1)
        y = y_full[:, self.seq_len:]
        return y


class TemporalGradientBlock(nn.Module):
    """Temporal gradient residual correction (from v44)."""
    def __init__(self, seq_len, pred_len, d_hidden=32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(2, d_hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(d_hidden, d_hidden, kernel_size=3, padding=1),
        )
        self.task_gate = nn.Parameter(torch.zeros(2))
        self.proj = nn.Linear(seq_len - 1, pred_len)
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        B, T = x.shape
        trend = x[:, 1:] - x[:, :-1]
        accel = trend[:, 1:] - trend[:, :-1]
        accel = F.pad(accel, (1, 0))
        grads = torch.stack([trend, accel], dim=1)
        features = self.conv(grads)
        alpha = torch.softmax(self.task_gate, dim=0)
        gated = alpha[0] * grads[:, 0:1, :] + alpha[1] * grads[:, 1:2, :]
        combined = features.mean(dim=1) + gated.squeeze(1)
        correction = self.proj(combined) * self.scale
        return correction


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        d_model = getattr(configs, 'd_model', 64)
        dropout = getattr(configs, 'dropout', 0.1)

        self.freq_len = self.seq_len // 2 + 1
        self.target_freq_len = self.pred_len // 2 + 1

        self.revin = RevIN(self.n_vars, affine=False)

        # Symmetric moving average decomposition
        moving_avg = getattr(configs, 'moving_avg', 25)
        self.decomp = MovingAvgDecomp(kernel_size=moving_avg)

        # Trend branch: simple linear (like DLinear)
        self.trend_linear = nn.Linear(self.seq_len, self.pred_len)

        # Hybrid Frequency Branch: ReIm (full spectrum) + FreqExtrap (top-K)
        self.reim_block = ReImBlock(
            self.freq_len, self.target_freq_len,
            d_hidden=min(d_model, 64),
        )
        n_freq = min(25, self.seq_len // 2 + 1)
        self.freq_extrap = FrequencyExtrapolation(
            self.seq_len, self.pred_len,
            n_freq=n_freq, d_hidden=min(d_model, 32),
        )
        self.freq_gate = nn.Parameter(torch.zeros(self.pred_len))

        # EIA fusion
        self.eia_beta = nn.Parameter(torch.zeros(self.pred_len))

        # Temporal Gradient Block
        self.tgb = TemporalGradientBlock(
            self.seq_len, self.pred_len,
            d_hidden=min(32, d_model // 2),
        )

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        # Decomposition
        trend, seasonal = self.decomp(x_ci)

        # Trend branch: simple linear projection
        y_trend = self.trend_linear(trend)

        # Seasonal branch: FFT → Hybrid ReIm + FreqExtrap
        seasonal_f32 = seasonal.float()
        S_freq = torch.fft.rfft(seasonal_f32, dim=-1)

        # ReIm path
        Y_season_freq = self.reim_block(S_freq)
        y_reim = torch.fft.irfft(Y_season_freq, n=self.pred_len, dim=-1)

        # FreqExtrap path
        y_extrap = self.freq_extrap(seasonal)

        # Gated hybrid
        fg = torch.sigmoid(self.freq_gate)
        y_seasonal = fg * y_reim + (1 - fg) * y_extrap

        # Temporal gradient correction
        y_gradient = self.tgb(x_ci)

        # EIA fusion: y = 2 * (beta * trend + (1-beta) * seasonal) + gradient
        beta = torch.sigmoid(self.eia_beta)
        y = 2.0 * (beta * y_trend + (1 - beta) * y_seasonal) + y_gradient

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
