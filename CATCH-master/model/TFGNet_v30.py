"""
TFGNet v30: Dual-Branch Patch-Attention + Frequency Network

True dual-branch architecture:
  Time Branch: Patch tokenization + lightweight self-attention
    - Period-aligned patches (ps=24 for daily)
    - Single-head attention (input-dependent routing with minimal overhead)
    - FFN for non-linear transform
    → Gives input-adaptive temporal prediction

  Frequency Branch: Direct frequency-domain processing
    - FFT → learnable amplitude/phase modulation → spectral extrapolation
    - Captures periodic patterns that attention might miss
    → Gives frequency-based prediction

  Fusion: Gated combination
    y = gate * y_time + (1-gate) * y_freq
    where gate is learned from spectral features (input-dependent)

Why this should work:
  - PatchTST (attention only) = 0.370 on ETTh1-96
  - Our SpectralBranch captures complementary frequency patterns
  - Gated fusion adapts per-sample to which branch is more reliable
  - With L=96, attention over 4 patches is very cheap (4×4 attention)

Architecture:
  RevIN → CI → Decompose →
    Seasonal:
      Time: PatchAttention(seasonal) → y_time
      Freq: SpectralPredictor(seasonal) → y_freq
      Fusion: AdaptiveGate(seasonal) → y_seasonal
    Trend: Linear(T → H)
    y = y_seasonal + y_trend
  → RevIN denorm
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


class PatchAttentionBlock(nn.Module):
    """Attention-based patch mixing: input-dependent routing over patches."""
    def __init__(self, d_model, n_heads=1, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads=n_heads,
                                          dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        h = self.norm1(x)
        h, _ = self.attn(h, h, h)
        x = x + h
        h = self.norm2(x)
        h = self.ffn(h)
        x = x + h
        return x


class PatchAttentionEncoder(nn.Module):
    """Time-domain branch: patch embedding + attention layers."""
    def __init__(self, seq_len, pred_len, patch_size=24, d_model=64,
                 n_layers=2, n_heads=1, dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        self.pred_len = pred_len
        self.n_patches = seq_len // patch_size
        self.n_out_patches = max(1, (pred_len + patch_size - 1) // patch_size)

        self.patch_embed = nn.Linear(patch_size, d_model)

        # Learnable position embedding for patches
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)

        self.layers = nn.ModuleList([
            PatchAttentionBlock(d_model, n_heads=n_heads, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

        self.temporal_proj = nn.Linear(self.n_patches, self.n_out_patches)
        self.patch_decode = nn.Linear(d_model, patch_size)

    def forward(self, x):
        B, T = x.shape
        x_trim = x[:, :self.n_patches * self.patch_size]
        patches = x_trim.reshape(B, self.n_patches, self.patch_size)

        h = self.patch_embed(patches) + self.pos_embed

        for layer in self.layers:
            h = layer(h)
        h = self.norm(h)

        h = self.temporal_proj(h.permute(0, 2, 1)).permute(0, 2, 1)
        y_patches = self.patch_decode(h)
        y = y_patches.reshape(B, -1)[:, :self.pred_len]
        return y


class SpectralPredictor(nn.Module):
    """Frequency-domain branch: process in spectral domain.

    Combines spectral feature extraction with direct frequency-to-time mapping.
    Uses both magnitude and phase information.
    """
    def __init__(self, seq_len, pred_len, d_hidden=48):
        super().__init__()
        self.freq_dim = seq_len // 2 + 1
        self.pred_len = pred_len

        # Amplitude/phase processing
        self.amp_net = nn.Sequential(
            nn.Linear(self.freq_dim, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
        )
        self.phase_net = nn.Sequential(
            nn.Linear(self.freq_dim, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
        )

        # Combine amplitude and phase features → prediction
        self.predictor = nn.Sequential(
            nn.Linear(d_hidden * 2, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, pred_len),
        )

        # Small init for stability
        nn.init.xavier_uniform_(self.predictor[2].weight, gain=0.1)
        nn.init.zeros_(self.predictor[2].bias)

    def forward(self, x):
        X_f = torch.fft.rfft(x.float(), dim=-1)
        amp = X_f.abs()
        phase = X_f.angle()

        amp_feat = self.amp_net(amp)
        phase_feat = self.phase_net(phase)
        combined = torch.cat([amp_feat, phase_feat], dim=-1)

        return self.predictor(combined)


class AdaptiveGate(nn.Module):
    """Learn to weight time vs frequency predictions based on input."""
    def __init__(self, seq_len, pred_len):
        super().__init__()
        freq_dim = seq_len // 2 + 1
        self.gate_net = nn.Sequential(
            nn.Linear(freq_dim, 32),
            nn.GELU(),
            nn.Linear(32, pred_len),
            nn.Sigmoid(),
        )

    def forward(self, x):
        X_f = torch.fft.rfft(x.float(), dim=-1)
        return self.gate_net(X_f.abs())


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
            patch_size = self._auto_patch_size()
        self.patch_size = patch_size

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))
        self.decomposition = SeriesDecomposition(kernel_size=moving_avg)

        # Time branch: Patch + Attention
        self.time_branch = PatchAttentionEncoder(
            self.seq_len, self.pred_len,
            patch_size=patch_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=1,
            dropout=dropout,
        )

        # Frequency branch: Spectral processing
        self.freq_branch = SpectralPredictor(
            self.seq_len, self.pred_len,
            d_hidden=min(d_model, 48),
        )

        # Adaptive fusion gate
        self.fusion_gate = AdaptiveGate(self.seq_len, self.pred_len)

        # Trend
        self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

    def _auto_patch_size(self):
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

        # Dual-branch prediction on seasonal
        y_time = self.time_branch(seasonal)
        y_freq = self.freq_branch(seasonal)

        # Adaptive gated fusion
        gate = self.fusion_gate(seasonal)  # [B*C, pred_len], values in (0,1)
        y_seasonal = gate * y_time + (1 - gate) * y_freq

        # Trend
        y_trend = self.linear_trend(trend)

        y = y_seasonal + y_trend

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
