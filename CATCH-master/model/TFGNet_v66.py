"""
TFGNet v66: FITS-Inspired Direct Frequency Mapping

Key idea: Replace the 2-layer ReIm MLP (freq_in → 64 → freq_out) with a
single complex-valued linear layer (freq_in → freq_out) — NO bottleneck.
Inspired by FITS (ICLR 2024) which shows a single frequency-domain linear
layer achieves competitive results.

1. **Direct ReIm (no bottleneck)**: Single linear layer maps frequencies directly.
   Avoids information loss at pred=192/336 where freq_out > d_hidden=64.
   More params per layer but no compression.

2. **SpectralDropout (p=0.15)**: Stronger dropout to regularize the larger layer.

3. **Freq-Only architecture**: No PatchMLP/disentangler (same as v65).

4. **Residual skip connection**: Same as v63/v65, for stability.

Parameter comparison at pred=192 (freq_in=169, freq_out=97):
- v46 ReIm: 169*64 + 64*97 = 17K params (shared real/imag)
- v66 Direct: 169*97 = 16.4K params (shared real/imag) — actually FEWER!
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


class DirectReImBlock(nn.Module):
    """FITS-inspired single-layer frequency mapping with residual skip.

    No bottleneck — direct linear from freq_in to freq_out.
    """
    def __init__(self, freq_in, freq_out):
        super().__init__()
        self.freq_in = freq_in
        self.freq_out = freq_out
        self.linear = nn.Linear(freq_in, freq_out)
        nn.init.xavier_uniform_(self.linear.weight, gain=0.01)
        nn.init.zeros_(self.linear.bias)

    def _freq_skip(self, x_complex):
        if self.freq_out <= self.freq_in:
            return x_complex[:, :self.freq_out]
        else:
            pad = torch.zeros(
                x_complex.shape[0], self.freq_out - self.freq_in,
                device=x_complex.device, dtype=x_complex.dtype,
            )
            return torch.cat([x_complex, pad], dim=-1)

    def forward(self, x_complex):
        skip = self._freq_skip(x_complex)
        with torch.amp.autocast('cuda', enabled=False):
            real_out = self.linear(x_complex.real.float())
            imag_out = self.linear(x_complex.imag.float())
        correction = torch.complex(real_out, imag_out)
        return skip + correction


class SpectralDropout(nn.Module):
    """Randomly zero out frequency bins during training."""
    def __init__(self, p=0.15):
        super().__init__()
        self.p = p

    def forward(self, x_complex):
        if not self.training or self.p == 0:
            return x_complex
        mask = torch.bernoulli(
            torch.full(x_complex.shape, 1.0 - self.p,
                       device=x_complex.device)
        )
        return x_complex * mask / (1.0 - self.p)


class FrequencyExtrapolation(nn.Module):
    """Top-K frequency extrapolation."""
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
    """Temporal gradient residual correction."""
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

        self.freq_len = self.seq_len // 2 + 1
        self.target_freq_len = self.pred_len // 2 + 1

        self.revin = RevIN(self.n_vars, affine=False)

        # Spectral dropout for regularization (stronger for larger layer)
        self.spec_dropout = SpectralDropout(p=0.15)

        # Direct ReIm block: FITS-style single linear + residual skip
        self.reim_block = DirectReImBlock(
            self.freq_len, self.target_freq_len,
        )

        # FreqExtrap for long-horizon robustness
        n_freq = min(25, self.seq_len // 2 + 1)
        self.freq_extrap = FrequencyExtrapolation(
            self.seq_len, self.pred_len,
            n_freq=n_freq, d_hidden=min(d_model, 32),
        )

        # Gated combination of ReIm and FreqExtrap
        self.freq_gate = nn.Parameter(torch.zeros(self.pred_len))

        # Temporal Gradient Block
        self.tgb = TemporalGradientBlock(
            self.seq_len, self.pred_len,
            d_hidden=min(32, d_model // 2),
        )

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        # FFT on full signal (no decomposition)
        x_f32 = x_ci.float()
        X_freq = torch.fft.rfft(x_f32, dim=-1)

        # Spectral dropout
        X_freq_aug = self.spec_dropout(X_freq)

        # ReIm path: residual frequency mapping
        Y_freq = self.reim_block(X_freq_aug)
        y_reim = torch.fft.irfft(Y_freq, n=self.pred_len, dim=-1)

        # FreqExtrap path
        y_extrap = self.freq_extrap(x_ci)

        # Gated combination
        fg = torch.sigmoid(self.freq_gate)
        y = fg * y_reim + (1 - fg) * y_extrap

        # Temporal gradient correction
        y_gradient = self.tgb(x_ci)
        y = y + y_gradient

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
