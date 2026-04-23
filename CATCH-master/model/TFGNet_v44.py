"""
TFGNet v44: v33c + Temporal Gradient Residual (GFMixer-inspired)

Addresses the frequency bias problem: top-K frequency selection in FrequencyExtrapolation
misses low-amplitude but informative patterns (trend reversals, accelerations).

Adds a lightweight Temporal Gradient Block (TGB) as a residual correction:
1. Compute first-order gradient T(t) = x(t) - x(t-1) (slope/trend changes)
2. Compute second-order gradient A(t) = T(t) - T(t-1) (acceleration/curvature)
3. Conv1d feature enhancement
4. Task-adaptive gating: learnable softmax selects trend vs acceleration emphasis
5. Project from seq_len to pred_len
6. Add residually to the seasonal prediction

This is orthogonal to existing time+freq branches and captures geometric features
that both PatchMLP and FreqExtrapolation miss.

Reference: GFMixer (WWW 2026) - Temporal Gradient Block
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


class MixerBlock(nn.Module):
    def __init__(self, n_tokens, d_model, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.token_mix = nn.Sequential(
            nn.Linear(n_tokens, n_tokens),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.channel_mix = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        h = self.norm1(x)
        h = self.token_mix(h.transpose(-1, -2)).transpose(-1, -2)
        x = x + h
        h = self.norm2(x)
        h = self.channel_mix(h)
        x = x + h
        return x


class PatchMLP(nn.Module):
    def __init__(self, seq_len, pred_len, patch_size=16, d_model=64, n_layers=2, dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        self.pred_len = pred_len
        self.n_patches = seq_len // patch_size
        self.n_out_patches = max(1, (pred_len + patch_size - 1) // patch_size)

        self.patch_embed = nn.Linear(patch_size, d_model)
        self.mixer = nn.ModuleList([
            MixerBlock(self.n_patches, d_model, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.temporal_proj = nn.Linear(self.n_patches, self.n_out_patches)
        self.patch_decode = nn.Linear(d_model, patch_size)

    def forward(self, x):
        B, T = x.shape
        x_trim = x[:, :self.n_patches * self.patch_size]
        patches = x_trim.reshape(B, self.n_patches, self.patch_size)
        h = self.patch_embed(patches)
        for block in self.mixer:
            h = block(h)
        h = self.norm(h)
        h = self.temporal_proj(h.permute(0, 2, 1)).permute(0, 2, 1)
        y_patches = self.patch_decode(h)
        y = y_patches.reshape(B, -1)[:, :self.pred_len]
        return y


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


class TemporalGradientBlock(nn.Module):
    """GFMixer-inspired Temporal Gradient Block.

    Captures low-amplitude geometric features (slopes, curvatures) that
    top-K frequency selection misses. Operates as a lightweight residual
    correction to the main prediction.

    Gradient signals:
    - Trend: T(t) = x(t) - x(t-1)  [first-order difference / slope]
    - Acceleration: A(t) = T(t) - T(t-1)  [second-order difference / curvature]
    """
    def __init__(self, seq_len, pred_len, d_hidden=32):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len

        # Conv feature enhancement (processes stacked [trend, acceleration])
        self.conv = nn.Sequential(
            nn.Conv1d(2, d_hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(d_hidden, d_hidden, kernel_size=3, padding=1),
        )

        # Task-adaptive gating: learn to balance trend vs acceleration
        self.task_gate = nn.Parameter(torch.zeros(2))

        # Temporal projection: seq_len-1 → pred_len
        self.proj = nn.Linear(seq_len - 1, pred_len)

        # Scale parameter (start small for stable training)
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        B, T = x.shape

        # Compute gradients
        trend = x[:, 1:] - x[:, :-1]       # (B, T-1) first-order
        accel = trend[:, 1:] - trend[:, :-1]  # (B, T-2) second-order
        # Pad acceleration to match trend length
        accel = F.pad(accel, (1, 0))  # (B, T-1)

        # Stack and enhance with conv
        grads = torch.stack([trend, accel], dim=1)  # (B, 2, T-1)
        features = self.conv(grads)  # (B, d_hidden, T-1)

        # Task-adaptive gating
        alpha = torch.softmax(self.task_gate, dim=0)  # (2,)
        gated = alpha[0] * grads[:, 0:1, :] + alpha[1] * grads[:, 1:2, :]  # (B, 1, T-1)

        # Combine: conv features (rich) + gated gradients (direct)
        combined = features.mean(dim=1) + gated.squeeze(1)  # (B, T-1)

        # Project to prediction length
        correction = self.proj(combined) * self.scale

        return correction


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        moving_avg = getattr(configs, 'moving_avg', 49)
        d_model = getattr(configs, 'd_model', 64)
        n_layers = getattr(configs, 'e_layers', 2)
        dropout = getattr(configs, 'dropout', 0.1)

        n_heads = getattr(configs, 'n_heads', 0)
        if n_heads >= 4 and self.seq_len // n_heads >= 4:
            patch_size = n_heads
        else:
            patch_size = self._select_patch_size()

        self.revin = RevIN(self.n_vars, affine=False)
        self.decomposition = SeriesDecomposition(kernel_size=moving_avg)

        # Time Branch (same as v33c)
        self.time_branch = PatchMLP(
            self.seq_len, self.pred_len,
            patch_size=patch_size, d_model=d_model,
            n_layers=n_layers, dropout=dropout,
        )

        # Frequency Branch (same as v33c)
        n_freq = min(25, self.seq_len // 2 + 1)
        self.freq_branch = FrequencyExtrapolation(
            self.seq_len, self.pred_len,
            n_freq=n_freq, d_hidden=min(d_model, 32),
        )

        # Time-biased gate (same as v33c)
        self.fusion_gate = nn.Parameter(torch.full((self.pred_len,), -2.0))

        # Trend
        self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

        # NEW: Temporal Gradient Block (residual correction)
        self.tgb = TemporalGradientBlock(
            self.seq_len, self.pred_len,
            d_hidden=min(32, d_model // 2),
        )

    def _select_patch_size(self):
        T = self.seq_len
        for ps in [24, 16, 12, 8]:
            if T // ps >= 4:
                return ps
        return max(4, T // 6)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        seasonal, trend = self.decomposition(x_ci)

        # Main branches (same as v33c)
        y_time = self.time_branch(seasonal)
        y_freq = self.freq_branch(seasonal)

        gate = torch.sigmoid(self.fusion_gate)
        y_seasonal = gate * y_freq + (1 - gate) * y_time

        y_trend = self.linear_trend(trend)

        # Temporal gradient correction (operates on raw normalized input)
        y_gradient = self.tgb(x_ci)

        # Final prediction: base + gradient residual
        y = y_seasonal + y_trend + y_gradient

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
