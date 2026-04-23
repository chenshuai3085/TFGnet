"""
TFGNet v43: Multi-Scale PatchMLP + Frequency Branch

Key insight: different prediction horizons benefit from different patch granularities.
- Small patches (ps=8): fine-grained local patterns → best for short horizons
- Standard patches (ps=16): standard granularity → best for mid horizons
- Large patches (ps=32+): broad patterns → best for long horizons

Architecture:
  RevIN → MA decomposition → seasonal + trend
  seasonal → [Small PatchMLP (ps=8) | Standard PatchMLP (ps=16) | Large PatchMLP (ps=32)]
           → per-horizon weighted fusion
  seasonal → FrequencyExtrapolation → freq prediction
  trend → Linear → trend prediction

  final = sigmoid_gate * freq + (1-sigmoid_gate) * (multi_scale_time + trend)

This gives the model 3 temporal scales to work with, addressing the mid-horizon
gap where neither fine-grained nor coarse patterns alone suffice.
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

        self.revin = RevIN(self.n_vars, affine=False)
        self.decomposition = SeriesDecomposition(kernel_size=moving_avg)

        # Multi-scale PatchMLP branches
        # Small patches: fine-grained (good for short horizons)
        ps_small = 8
        # Standard patches: from n_heads or default selection
        n_heads = getattr(configs, 'n_heads', 0)
        if n_heads >= 4 and self.seq_len // n_heads >= 4:
            ps_std = n_heads
        else:
            ps_std = self._select_patch_size()
        # Large patches: coarse (good for long horizons)
        ps_large = min(48, self.seq_len // 4)
        if ps_large <= ps_std:
            ps_large = ps_std * 2

        self.n_scales = 3
        d_small = max(32, d_model // 2)
        d_large = max(32, d_model // 2)

        self.small_branch = PatchMLP(
            self.seq_len, self.pred_len,
            patch_size=ps_small, d_model=d_small,
            n_layers=max(1, n_layers - 1), dropout=dropout,
        )
        self.std_branch = PatchMLP(
            self.seq_len, self.pred_len,
            patch_size=ps_std, d_model=d_model,
            n_layers=n_layers, dropout=dropout,
        )
        self.large_branch = PatchMLP(
            self.seq_len, self.pred_len,
            patch_size=ps_large, d_model=d_large,
            n_layers=max(1, n_layers - 1), dropout=dropout,
        )

        # Per-horizon multi-scale fusion (softmax over 3 scales)
        self.scale_logits = nn.Parameter(torch.zeros(self.pred_len, self.n_scales))
        with torch.no_grad():
            self.scale_logits[:, 0] = 0.0   # small (fine-grained)
            self.scale_logits[:, 1] = 1.5   # standard (favored)
            self.scale_logits[:, 2] = 0.0   # large (coarse)

        # Frequency branch
        n_freq = min(25, self.seq_len // 2 + 1)
        self.freq_branch = FrequencyExtrapolation(
            self.seq_len, self.pred_len,
            n_freq=n_freq, d_hidden=min(d_model, 32),
        )

        # Time-biased gate (same as v33c: 88% time init)
        self.fusion_gate = nn.Parameter(torch.full((self.pred_len,), -2.0))

        # Trend
        self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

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

        # Multi-scale time predictions
        y_small = self.small_branch(seasonal)
        y_std = self.std_branch(seasonal)
        y_large = self.large_branch(seasonal)

        # Per-horizon scale fusion
        scale_w = torch.softmax(self.scale_logits, dim=-1)
        y_time = (scale_w[:, 0] * y_small +
                  scale_w[:, 1] * y_std +
                  scale_w[:, 2] * y_large)

        # Frequency prediction
        y_freq = self.freq_branch(seasonal)

        # Time-freq gate (same as v33c)
        gate = torch.sigmoid(self.fusion_gate)
        y_seasonal = gate * y_freq + (1 - gate) * y_time

        # Trend
        y_trend = self.linear_trend(trend)
        y = y_seasonal + y_trend

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
