"""
TFGNet v30b: PatchMLP + Cross-Attention Frequency Fusion

Key insight from v26-v30 experiments:
  - PatchMLP at L=96, ps=24 is optimal for temporal prediction (0.3708)
  - Adding complexity to the mixer (FA, TGB, attention) hurts
  - Multi-scale helps slightly but requires more params per scale
  - v30's attention overfits with 103K params

New approach: keep v26's PatchMLP backbone but use cross-attention between
patch features and spectral features for the FUSION step.

Instead of simple scalar mixing (y_seasonal + α * y_spec), let each
prediction timestep attend to spectral features to learn which frequency
components are relevant for that timestep.

Architecture:
  RevIN → CI → Decompose →
    Seasonal:
      h_patch = PatchMLP_encoder(seasonal)  → [B, n_out_patches, d]
      h_spec = SpectralEncoder(seasonal)    → [B, K, d] (K spectral tokens)
      h_fused = CrossAttention(q=h_patch, kv=h_spec) + h_patch
      y_seasonal = decode(h_fused)
    Trend: Linear(T → H)
    y = y_seasonal + y_trend
  → RevIN denorm

This is lighter than v30 because:
  - Self-attention over 4 patches is gone (MLP mixing is better at this scale)
  - Cross-attention: 4 queries × K keys (small)
  - Spectral info enters through attention, not as a separate prediction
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


class PatchMLPEncoder(nn.Module):
    """PatchMLP that returns intermediate features (not decoded)."""
    def __init__(self, seq_len, pred_len, patch_size=24, d_model=64,
                 n_layers=2, dropout=0.1):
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

    def forward(self, x):
        B, T = x.shape
        x_trim = x[:, :self.n_patches * self.patch_size]
        patches = x_trim.reshape(B, self.n_patches, self.patch_size)

        h = self.patch_embed(patches)
        for block in self.mixer:
            h = block(h)
        h = self.norm(h)

        # Project to output patches (keep as features, don't decode yet)
        h = self.temporal_proj(h.permute(0, 2, 1)).permute(0, 2, 1)
        return h  # [B, n_out_patches, d_model]


class SpectralTokenizer(nn.Module):
    """Convert FFT into K spectral tokens for cross-attention."""
    def __init__(self, seq_len, d_model, n_tokens=8):
        super().__init__()
        freq_dim = seq_len // 2 + 1
        self.n_tokens = n_tokens
        # Project freq bins into n_tokens spectral tokens
        self.freq_proj = nn.Linear(freq_dim, n_tokens)
        # Project 2 (real/imag or amp/phase) into d_model
        self.feat_proj = nn.Linear(2, d_model)

    def forward(self, x):
        X_f = torch.fft.rfft(x.float(), dim=-1)
        amp = X_f.abs()       # [B, freq_dim]
        phase = X_f.angle()   # [B, freq_dim]

        # Create spectral tokens
        amp_tokens = self.freq_proj(amp)     # [B, n_tokens]
        phase_tokens = self.freq_proj(phase) # [B, n_tokens]

        # Stack and project to d_model
        tokens = torch.stack([amp_tokens, phase_tokens], dim=-1)  # [B, n_tokens, 2]
        tokens = self.feat_proj(tokens)  # [B, n_tokens, d_model]
        return tokens


class CrossAttentionFusion(nn.Module):
    """Patch features attend to spectral tokens."""
    def __init__(self, d_model, n_heads=1, dropout=0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.norm_out = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, h_patch, h_spec):
        """
        h_patch: [B, n_out_patches, d] - temporal features (queries)
        h_spec:  [B, K, d] - spectral tokens (keys/values)
        """
        q = self.norm_q(h_patch)
        kv = self.norm_kv(h_spec)
        h, _ = self.cross_attn(q, kv, kv)
        h_patch = h_patch + h

        h = self.norm_out(h_patch)
        h = self.ffn(h)
        h_patch = h_patch + h
        return h_patch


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
        self.n_out_patches = max(1, (self.pred_len + patch_size - 1) // patch_size)

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))
        self.decomposition = SeriesDecomposition(kernel_size=moving_avg)

        # PatchMLP encoder (returns features, not decoded output)
        self.patch_encoder = PatchMLPEncoder(
            self.seq_len, self.pred_len,
            patch_size=patch_size,
            d_model=d_model,
            n_layers=n_layers,
            dropout=dropout,
        )

        # Spectral tokenizer
        n_spec_tokens = 8
        self.spectral_tokenizer = SpectralTokenizer(
            self.seq_len, d_model, n_tokens=n_spec_tokens
        )

        # Cross-attention fusion
        self.fusion = CrossAttentionFusion(d_model, n_heads=1, dropout=dropout)

        # Decode fused features to prediction
        self.patch_decode = nn.Linear(d_model, patch_size)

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

        # Time branch: PatchMLP encoder
        h_patch = self.patch_encoder(seasonal)  # [B*C, n_out, d]

        # Frequency branch: spectral tokens
        h_spec = self.spectral_tokenizer(seasonal)  # [B*C, K, d]

        # Cross-attention fusion
        h_fused = self.fusion(h_patch, h_spec)  # [B*C, n_out, d]

        # Decode
        y_patches = self.patch_decode(h_fused)  # [B*C, n_out, ps]
        y_seasonal = y_patches.reshape(B * C, -1)[:, :self.pred_len]

        # Trend
        y_trend = self.linear_trend(trend)

        y = y_seasonal + y_trend

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
