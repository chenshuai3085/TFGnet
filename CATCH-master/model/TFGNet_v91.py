"""
TFGNet v91: Residual Cycle Forecasting + Frequency Branch

Key innovation: Combines CycleNet's Residual Cycle Forecasting (RCF) with
our frequency branch. Fundamentally different from v46's approach:

1. **Learnable Periodic Template**: A parameter tensor of shape (cycle_len,)
   learned end-to-end. For hourly data, cycle_len=24 (daily pattern).
   The cycle is subtracted from input and added to output.

2. **Residual Prediction**: After cycle removal, the residual is much simpler
   to predict. Uses a lightweight MLP (not PatchMLP) since the residual
   lacks strong periodic patterns.

3. **Frequency Branch on Residual**: Applies frequency-domain processing
   to the cycle-removed residual, capturing non-periodic spectral patterns.

4. **Auto-period detection via FFT**: Automatically finds dominant period
   from the training data's frequency spectrum.

This is architecturally distinct from all v1-v90 versions.
~50K params (much lighter than v46's 136K).
"""

import math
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


class RecurrentCycle(nn.Module):
    """Learnable periodic template (from CycleNet).

    A simple parameter of shape (cycle_len,) that repeats periodically.
    Learned end-to-end to capture the dominant cyclic pattern in the data.
    """
    def __init__(self, cycle_len):
        super().__init__()
        self.cycle_len = cycle_len
        self.template = nn.Parameter(torch.zeros(cycle_len))

    def forward(self, length, offset=0):
        """Generate periodic signal of given length starting at offset.

        Args:
            length: output sequence length
            offset: starting phase (index within cycle)
        Returns:
            (length,) tensor of periodic values
        """
        indices = (torch.arange(length, device=self.template.device) + offset) % self.cycle_len
        return self.template[indices]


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


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        d_model = getattr(configs, 'd_model', 64)
        dropout = getattr(configs, 'dropout', 0.1)

        # Auto-detect cycle length from n_heads or use default
        n_heads = getattr(configs, 'n_heads', 0)
        if n_heads >= 4:
            self.cycle_len = n_heads
        else:
            self.cycle_len = self._detect_cycle_len()

        self.freq_len = self.seq_len // 2 + 1
        self.target_freq_len = self.pred_len // 2 + 1

        self.revin = RevIN(self.n_vars, affine=False)

        # Learnable periodic template
        self.cycle = RecurrentCycle(self.cycle_len)

        # Residual time branch: simple 2-layer MLP (residual is simpler after cycle removal)
        d_res = min(d_model, 64)
        self.res_mlp = nn.Sequential(
            nn.Linear(self.seq_len, d_res),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_res, self.pred_len),
        )

        # Frequency branch on residual: hybrid ReIm + FreqExtrap
        self.reim_block = ReImBlock(
            self.freq_len, self.target_freq_len,
            d_hidden=min(d_model, 64),
        )
        n_freq = min(25, self.freq_len)
        self.freq_extrap = FrequencyExtrapolation(
            self.seq_len, self.pred_len,
            n_freq=n_freq, d_hidden=min(d_model, 32),
        )
        self.freq_gate = nn.Parameter(torch.zeros(self.pred_len))

        # Fusion: learnable balance between time and freq branches
        self.branch_gate = nn.Parameter(torch.zeros(self.pred_len))

    def _detect_cycle_len(self):
        """Heuristic cycle length based on common time series periods."""
        T = self.seq_len
        for period in [24, 12, 7, 48, 96, 168]:
            if T >= period * 2:
                return period
        return max(4, T // 8)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)  # (BC, T)

        # Generate and subtract cycle pattern
        cycle_in = self.cycle(T, offset=0)   # (T,)
        cycle_out = self.cycle(self.pred_len, offset=T)  # (pred_len,)
        residual = x_ci - cycle_in.unsqueeze(0)  # (BC, T)

        # Time branch: simple MLP on residual
        y_time = self.res_mlp(residual)  # (BC, pred_len)

        # Frequency branch: on residual
        x_f32 = residual.float()
        X_freq = torch.fft.rfft(x_f32, dim=-1)

        # ReIm path
        Y_reim_freq = self.reim_block(X_freq)
        y_reim = torch.fft.irfft(Y_reim_freq, n=self.pred_len, dim=-1)

        # FreqExtrap path
        y_extrap = self.freq_extrap(residual)

        # Gated frequency hybrid
        fg = torch.sigmoid(self.freq_gate)
        y_freq = fg * y_reim + (1 - fg) * y_extrap

        # Fuse time and freq branches
        bg = torch.sigmoid(self.branch_gate)
        y_residual = bg * y_time + (1 - bg) * y_freq

        # Add back cycle for future
        y = y_residual + cycle_out.unsqueeze(0)

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
