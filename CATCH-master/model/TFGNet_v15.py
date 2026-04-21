"""
TFGNet v15: DLinear + Spectral Domain Prediction

Key insight: v8c's spectral MLP treats FFT features as generic inputs.
Instead, PREDICT IN FREQUENCY DOMAIN: learn a cross-frequency mixing matrix
that maps input spectrum to output spectrum, then IFFT back.

This is more principled because:
1. Preserves spectral structure (output is valid frequency decomposition)
2. Cross-frequency mixing captures harmonic relationships
3. Frequency-domain linear = convolution in time domain (richer than point-wise)
4. Very lightweight: 2K × 2K' parameters (K~49 for sl=96)

Architecture:
  RevIN → Decompose →
  Time branch: DLinear(seasonal) + DLinear(trend)
  Freq branch: FFT → cross-frequency linear → IFFT → pred
  → y_base + scale * y_freq → RevIN denorm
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


class SpectralPredictor(nn.Module):
    """Predict in frequency domain: FFT → cross-frequency mixing → IFFT."""
    def __init__(self, seq_len, pred_len, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        freq_in = seq_len // 2 + 1
        freq_out = pred_len // 2 + 1

        self.freq_mixing = nn.Sequential(
            nn.Linear(freq_in * 2, freq_out * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(freq_out * 2, freq_out * 2),
        )

    def forward(self, x):
        """x: [B*C, T] → [B*C, H]"""
        X = torch.fft.rfft(x.float(), dim=-1)
        feat = torch.cat([X.real, X.imag], dim=-1)
        out = self.freq_mixing(feat)
        freq_out = out.shape[-1] // 2
        Y = torch.complex(out[..., :freq_out].float(), out[..., freq_out:].float())
        y = torch.fft.irfft(Y, n=self.pred_len)
        return y


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        dropout = getattr(configs, 'dropout', 0.1)
        moving_avg = getattr(configs, 'moving_avg', 49)

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))
        self.decomposition = SeriesDecomposition(kernel_size=moving_avg)

        self.linear_seasonal = nn.Linear(self.seq_len, self.pred_len)
        self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

        self.spectral_pred = SpectralPredictor(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            dropout=dropout,
        )
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        seasonal, trend = self.decomposition(x_ci)
        y_base = self.linear_seasonal(seasonal) + self.linear_trend(trend)

        y_spectral = self.spectral_pred(x_ci)
        scale = torch.tanh(self.residual_scale) * 0.5
        y = y_base + scale * y_spectral

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
