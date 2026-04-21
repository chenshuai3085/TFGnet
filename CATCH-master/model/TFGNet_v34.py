"""
TFGNet v34: DLinear + Frequency Extrapolation Dual-Branch

Insight: PatchMLP has a temporal_proj bottleneck that ruins long-horizon
predictions. DLinear (simple linear) naturally handles all horizons because
Linear(L→P) has no information bottleneck — every output sees every input.

Architecture:
  RevIN → CI → Series Decomposition →
    Seasonal:
      - Time Branch: Linear(L→P) — direct temporal mapping, like DLinear
      - Freq Branch: FFT → MLP → IFFT — spectral extrapolation
      - Fusion: per-timestep learned gate
    Trend:
      - Linear(L→P) — direct trend projection
  → RevIN denorm

This is the simplest dual-branch model. The time branch is DLinear's linear
(proven at long horizons: 0.472 on ETTh1-720). The frequency branch adds
spectral inductive bias for periodic patterns. The fusion learns when to
trust each branch per output position.

If this beats DLinear, the frequency branch provides clear value.
If this beats PatchMLP-based v33, the linear backbone is more appropriate.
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

        moving_avg = getattr(configs, 'moving_avg', 49)
        d_model = getattr(configs, 'd_model', 64)

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))
        self.decomposition = SeriesDecomposition(kernel_size=moving_avg)

        # Time Branch: simple linear (DLinear-style)
        self.linear_seasonal = nn.Linear(self.seq_len, self.pred_len)

        # Frequency Branch: spectral extrapolation
        n_freq = min(25, self.seq_len // 2 + 1)
        self.freq_branch = FrequencyExtrapolation(
            self.seq_len, self.pred_len,
            n_freq=n_freq,
            d_hidden=min(d_model, 32),
        )

        # Complementary fusion gate
        self.fusion_gate = nn.Parameter(torch.zeros(self.pred_len))

        # Trend
        self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        seasonal, trend = self.decomposition(x_ci)

        # Time Branch: direct linear mapping
        y_time = self.linear_seasonal(seasonal)

        # Frequency Branch: spectral extrapolation
        y_freq = self.freq_branch(seasonal)

        # Complementary Fusion
        gate = torch.sigmoid(self.fusion_gate)
        y_seasonal = gate * y_freq + (1 - gate) * y_time

        # Trend
        y_trend = self.linear_trend(trend)

        y = y_seasonal + y_trend

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
