"""
TFGNet v27: Frequency-Aware Patch-MLP (FAPatchMLP)

Key innovation: modulate the MLP mixer's token mixing with spectral features.
This makes the model frequency-aware without using attention.

GFMixer's FAB rotates Q/K vectors based on multi-frequency encodings.
We achieve analogous frequency awareness by:
  1. Computing spectral features from input FFT
  2. Using FiLM-style modulation: the token mixing output is gated and
     biased by spectral features → different spectral patterns activate
     different mixing behaviors

This is the MLP-mixer equivalent of Fourier-Aware Attention.

Architecture:
  RevIN → CI → Decompose →
    Seasonal:
      FFT → spectral features
      Patchify → embed
      N × FreqAwareMixerBlock(patches, spectral_features)
      → temporal_proj → decode → y_seasonal
    Trend: Linear(T → H)
    y = y_seasonal + y_trend
  → RevIN denorm

Comparison:
  - v26 PatchMLP: token mixing is input-independent (same Linear for all)
  - v27 FAPatchMLP: token mixing is spectral-conditioned (different behavior
    for different spectral patterns)
  - GFMixer FAB: attention is frequency-rotated (requires O(n²) attention)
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


class FreqAwareMixerBlock(nn.Module):
    """MLP-Mixer block with frequency-conditioned token mixing.

    Token mixing is modulated by spectral features:
      h_mixed = Linear(h^T)^T
      gate = sigmoid(Linear(spec_feat))   → per-token importance from spectrum
      bias = Linear(spec_feat)             → per-token spectral bias
      h_out = h_mixed * gate + bias        → frequency-conditioned mixing

    This makes different spectral patterns activate different mixing behaviors,
    analogous to GFMixer's Fourier-Aware Attention but with O(n) complexity.
    """
    def __init__(self, n_tokens, d_model, spec_dim, dropout=0.1):
        super().__init__()
        # Token mixing (standard)
        self.norm1 = nn.LayerNorm(d_model)
        self.token_mix = nn.Sequential(
            nn.Linear(n_tokens, n_tokens),
            nn.GELU(),
        )

        # Frequency-aware modulation for token mixing
        self.freq_gate = nn.Sequential(
            nn.Linear(spec_dim, n_tokens),
            nn.Sigmoid(),
        )
        self.freq_bias = nn.Linear(spec_dim, n_tokens)
        nn.init.zeros_(self.freq_bias.bias)
        nn.init.xavier_uniform_(self.freq_bias.weight, gain=0.1)

        # Channel mixing (standard, not frequency-conditioned)
        self.norm2 = nn.LayerNorm(d_model)
        self.channel_mix = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, spec_feat):
        """
        Args:
            x: [B, n_tokens, d_model] - patch embeddings
            spec_feat: [B, spec_dim] - spectral features
        """
        # Frequency-aware token mixing
        h = self.norm1(x)
        h_mixed = self.token_mix(h.transpose(-1, -2)).transpose(-1, -2)  # [B, n_tokens, d]

        # Modulate with spectral features
        gate = self.freq_gate(spec_feat)  # [B, n_tokens]
        bias = self.freq_bias(spec_feat)  # [B, n_tokens]
        h_mixed = h_mixed * gate.unsqueeze(-1) + bias.unsqueeze(-1)

        x = x + h_mixed

        # Standard channel mixing
        h = self.norm2(x)
        h = self.channel_mix(h)
        x = x + h
        return x


class FAPatchMLP(nn.Module):
    """Frequency-Aware Patch MLP: PatchMLP with spectral-conditioned mixing."""
    def __init__(self, seq_len, pred_len, patch_size=24, d_model=64, n_layers=2,
                 spec_dim=32, dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        self.pred_len = pred_len
        self.n_patches = seq_len // patch_size
        self.n_out_patches = max(1, (pred_len + patch_size - 1) // patch_size)

        # Spectral feature extractor
        freq_dim = seq_len // 2 + 1
        self.spec_proj = nn.Sequential(
            nn.Linear(freq_dim, spec_dim),
            nn.GELU(),
        )
        self.spec_dim = spec_dim

        # Patch embedding
        self.patch_embed = nn.Linear(patch_size, d_model)

        # Frequency-aware mixer blocks
        self.mixer = nn.ModuleList([
            FreqAwareMixerBlock(self.n_patches, d_model, spec_dim, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

        # Prediction head
        self.temporal_proj = nn.Linear(self.n_patches, self.n_out_patches)
        self.patch_decode = nn.Linear(d_model, patch_size)

    def forward(self, x):
        B, T = x.shape

        # Spectral features
        X_f = torch.fft.rfft(x.float(), dim=-1)
        spec_feat = self.spec_proj(X_f.abs())  # [B, spec_dim]

        # Patchify and embed
        x_trim = x[:, :self.n_patches * self.patch_size]
        patches = x_trim.reshape(B, self.n_patches, self.patch_size)
        h = self.patch_embed(patches)  # [B, n_patches, d_model]

        # Frequency-aware mixing
        for block in self.mixer:
            h = block(h, spec_feat)
        h = self.norm(h)

        # Predict
        h = self.temporal_proj(h.permute(0, 2, 1)).permute(0, 2, 1)
        y_patches = self.patch_decode(h)
        y = y_patches.reshape(B, -1)[:, :self.pred_len]
        return y


class SpectralResidualBranch(nn.Module):
    """Lightweight frequency-domain residual."""
    def __init__(self, seq_len, pred_len, d_hidden=32):
        super().__init__()
        freq_dim = seq_len // 2 + 1
        self.fc = nn.Sequential(
            nn.Linear(freq_dim * 2, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, pred_len),
        )
        nn.init.xavier_uniform_(self.fc[0].weight, gain=0.5)
        nn.init.xavier_uniform_(self.fc[2].weight, gain=0.1)

    def forward(self, x):
        X_f = torch.fft.rfft(x.float(), dim=-1)
        spec_feat = torch.cat([X_f.real, X_f.imag], dim=-1)
        return self.fc(spec_feat)


class TemporalGradientBranch(nn.Module):
    """Temporal gradient features for shape correction."""
    def __init__(self, seq_len, pred_len, d_hidden=32):
        super().__init__()
        grad_len = seq_len - 2
        self.conv_enhance = nn.Conv1d(2, d_hidden, kernel_size=3, padding=1)
        self.proj = nn.Linear(grad_len, pred_len)
        nn.init.zeros_(self.proj.bias)
        nn.init.xavier_uniform_(self.proj.weight, gain=0.1)

    def forward(self, x):
        velocity = x[:, 1:] - x[:, :-1]
        acceleration = velocity[:, 1:] - velocity[:, :-1]
        velocity_trimmed = velocity[:, 1:]
        grad_stack = torch.stack([velocity_trimmed, acceleration], dim=1)
        enhanced = F.gelu(self.conv_enhance(grad_stack)).mean(dim=1)
        return self.proj(enhanced)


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

        # Patch size
        n_heads = getattr(configs, 'n_heads', 0)
        if n_heads >= 4 and self.seq_len // n_heads >= 4:
            patch_size = n_heads
        else:
            patch_size = self._auto_patch_size()
        self.patch_size = patch_size

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))
        self.decomposition = SeriesDecomposition(kernel_size=moving_avg)

        # Frequency-aware PatchMLP for seasonal
        self.fa_patch_mlp = FAPatchMLP(
            self.seq_len, self.pred_len,
            patch_size=patch_size,
            d_model=d_model,
            n_layers=n_layers,
            spec_dim=min(d_model, 32),
            dropout=dropout,
        )

        # Spectral residual
        self.spectral_branch = SpectralResidualBranch(
            self.seq_len, self.pred_len, d_hidden=min(d_model, 32)
        )
        self.spectral_scale = nn.Parameter(torch.tensor(0.5))

        # Trend
        self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

        # Gradient
        self.gradient_branch = TemporalGradientBranch(
            self.seq_len, self.pred_len, d_hidden=min(d_model, 32)
        )
        self.grad_scale = nn.Parameter(torch.tensor(0.0))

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

        # Frequency-aware PatchMLP on seasonal
        y_seasonal = self.fa_patch_mlp(seasonal)

        # Spectral residual
        y_spec = self.spectral_branch(seasonal)
        alpha = torch.sigmoid(self.spectral_scale)
        y_seasonal = y_seasonal + alpha * y_spec

        # Trend
        y_trend = self.linear_trend(trend)

        # Gradient
        y_grad = self.gradient_branch(x_ci)

        y = y_seasonal + y_trend + torch.tanh(self.grad_scale) * y_grad

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
