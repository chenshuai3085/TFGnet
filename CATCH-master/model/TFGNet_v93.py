"""
TFGNet v93: CycleNet RCF + SparseTSF Residual + Frequency Branch

Combines the best ideas:
1. CycleNet's RCF: learnable cycle template for explicit periodicity modeling
2. SparseTSF's cross-period sparse predictor on the RESIDUAL (after cycle removal)
3. Frequency branch (ReIm + FreqExtrap) on the residual
4. EIA fusion of time and freq predictions

Flow: input → RevIN → subtract cycle → [sparse MLP | freq branch] → fuse → add cycle → denorm

~40-60K params.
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
    """Learnable periodic template."""
    def __init__(self, cycle_len):
        super().__init__()
        self.cycle_len = cycle_len
        self.template = nn.Parameter(torch.zeros(cycle_len))

    def forward(self, length, offset=0):
        indices = (torch.arange(length, device=self.template.device) + offset) % self.cycle_len
        return self.template[indices]


class CrossPeriodSparse(nn.Module):
    """SparseTSF-style cross-period sparse forecasting on residual."""
    def __init__(self, seq_len, pred_len, period_len, d_hidden=32):
        super().__init__()
        self.period_len = period_len
        self.pred_len = pred_len
        self.n_periods_in = seq_len // period_len
        self.eff_seq_len = self.n_periods_in * period_len
        self.n_periods_out = max(1, (pred_len + period_len - 1) // period_len)

        self.sparse_pred = nn.Sequential(
            nn.Linear(self.n_periods_in, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, self.n_periods_out),
        )

    def forward(self, x):
        B, T = x.shape
        x_trim = x[:, -self.eff_seq_len:]
        x_sparse = x_trim.reshape(B, self.period_len, self.n_periods_in)
        y_sparse = self.sparse_pred(x_sparse)
        y = y_sparse.reshape(B, -1)[:, :self.pred_len]
        return y


class ReImBlock(nn.Module):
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

        n_heads = getattr(configs, 'n_heads', 0)
        if n_heads >= 4 and self.seq_len // n_heads >= 4:
            period_len = n_heads
        else:
            period_len = self._detect_period()
        self.period_len = period_len

        self.freq_len = self.seq_len // 2 + 1
        self.target_freq_len = self.pred_len // 2 + 1

        self.revin = RevIN(self.n_vars, affine=False)

        # CycleNet RCF: learnable periodic template
        self.cycle = RecurrentCycle(period_len)

        # SparseTSF sparse predictor on residual
        self.sparse_branch = CrossPeriodSparse(
            self.seq_len, self.pred_len, period_len,
            d_hidden=min(d_model, 32),
        )

        # Linear residual on residual
        self.linear_res = nn.Linear(self.seq_len, self.pred_len)

        # Frequency branch on residual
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

        # EIA fusion
        self.eia_beta = nn.Parameter(torch.zeros(self.pred_len))

    def _detect_period(self):
        T = self.seq_len
        for period in [24, 12, 48, 16, 8]:
            if T // period >= 4:
                return period
        return max(4, T // 6)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        # Subtract learned cycle
        cycle_in = self.cycle(T, offset=0)
        cycle_out = self.cycle(self.pred_len, offset=T)
        residual = x_ci - cycle_in.unsqueeze(0)

        # Time branch: sparse predictor + linear on residual
        y_sparse = self.sparse_branch(residual)
        y_linear = self.linear_res(residual)
        y_time = y_sparse + y_linear

        # Frequency branch on residual
        x_f32 = residual.float()
        X_freq = torch.fft.rfft(x_f32, dim=-1)

        Y_reim_freq = self.reim_block(X_freq)
        y_reim = torch.fft.irfft(Y_reim_freq, n=self.pred_len, dim=-1)

        y_extrap = self.freq_extrap(residual)

        fg = torch.sigmoid(self.freq_gate)
        y_freq = fg * y_reim + (1 - fg) * y_extrap

        # EIA fusion of time and freq
        beta = torch.sigmoid(self.eia_beta)
        y_residual = 2.0 * (beta * y_time + (1 - beta) * y_freq)

        # Add cycle back
        y = y_residual + cycle_out.unsqueeze(0)

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
