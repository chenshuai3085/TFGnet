"""
TFGNet v39: Frequency Disentanglement + PatchMixer Dual-Branch

Inspired by FreDN (AAAI 2026):
- Learnable Frequency Disentangler: separates trend/seasonal in frequency domain
  via per-frequency sigmoid gate: X_trend = X_fft * σ(M), X_season = X_fft * (1-σ(M))
  This avoids spectral leakage from time-domain decomposition (MA/EMA).
- ReIm Block: processes real and imaginary parts with shared MLP
- Time branch: PatchMixer on raw input (handles non-periodic patterns)
- Frequency branch: disentangle → ReIm seasonal MLP → extrapolate → iFFT
- Trend: disentangle → iFFT → Linear

Training: use --loss ATAN_MAE for best long-horizon results.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RevIN(nn.Module):
    def __init__(self, num_features, eps=1e-5, affine=True):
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


class FrequencyDisentangler(nn.Module):
    """Learnable frequency-domain decomposition (FreDN-style).

    For each frequency bin, learns a sigmoid gate that splits energy
    between trend (low-pass) and seasonal (band-pass) components.
    Initialized with log-decay prior: trend gets more weight at low freqs.
    """
    def __init__(self, freq_len):
        super().__init__()
        self.freq_len = freq_len
        init = torch.zeros(freq_len)
        for k in range(freq_len):
            if k == 0:
                init[k] = 3.0
            else:
                init[k] = -torch.log(torch.tensor(1.0 + k)).item()
        self.gate_logits = nn.Parameter(init)

    def forward(self, X_fft):
        """X_fft: [B, freq_len] complex tensor."""
        gate = torch.sigmoid(self.gate_logits)
        X_trend = X_fft * gate.unsqueeze(0)
        X_season = X_fft * (1 - gate).unsqueeze(0)
        return X_trend, X_season


class ReImMLP(nn.Module):
    """ReIm Block: shared real-valued MLP on real and imaginary parts.

    Y_season = MLP(X_r) + j * MLP(X_i)
    This is parameter-efficient (vs complex linear) while retaining
    frequency interaction capability.
    """
    def __init__(self, in_freq, out_freq, d_hidden=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_freq, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, out_freq),
        )
        nn.init.xavier_uniform_(self.mlp[0].weight, gain=0.5)
        nn.init.xavier_uniform_(self.mlp[2].weight, gain=0.1)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, X_complex):
        """X_complex: [B, in_freq] complex tensor → [B, out_freq] complex."""
        Y_r = self.mlp(X_complex.real)
        Y_i = self.mlp(X_complex.imag)
        return torch.complex(Y_r, Y_i)


class MixerBlock(nn.Module):
    def __init__(self, n_tokens, d_model, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.token_mix = nn.Sequential(
            nn.Linear(n_tokens, n_tokens * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(n_tokens * 2, n_tokens),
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


class PatchMixer(nn.Module):
    """Overlapping patch extraction + MLP-Mixer + decode."""
    def __init__(self, seq_len, pred_len, patch_size=16, stride=None,
                 d_model=64, n_layers=2, dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride or patch_size // 2
        self.pred_len = pred_len

        pad_len = max(0, self.stride - (seq_len - patch_size) % self.stride) \
            if (seq_len - patch_size) % self.stride != 0 else 0
        self.pad_len = pad_len
        n_patches = (seq_len + pad_len - patch_size) // self.stride + 1
        self.n_patches = n_patches
        self.n_out_patches = max(1, (pred_len + patch_size - 1) // patch_size)

        self.patch_embed = nn.Sequential(
            nn.Linear(patch_size, d_model),
            nn.GELU(),
        )
        self.pos_embed = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)

        self.mixer = nn.ModuleList([
            MixerBlock(n_patches, d_model, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.temporal_proj = nn.Linear(n_patches, self.n_out_patches)
        self.patch_decode = nn.Linear(d_model, patch_size)

    def forward(self, x):
        B, T = x.shape
        if self.pad_len > 0:
            x = F.pad(x, (0, self.pad_len), mode='replicate')
        patches = x.unfold(1, self.patch_size, self.stride)
        h = self.patch_embed(patches) + self.pos_embed
        for block in self.mixer:
            h = block(h)
        h = self.norm(h)
        h = self.temporal_proj(h.permute(0, 2, 1)).permute(0, 2, 1)
        y_patches = self.patch_decode(h)
        y = y_patches.reshape(B, -1)[:, :self.pred_len]
        return y


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        d_model = getattr(configs, 'd_model', 64)
        n_layers = getattr(configs, 'e_layers', 2)
        dropout = getattr(configs, 'dropout', 0.1)

        n_heads = getattr(configs, 'n_heads', 0)
        if n_heads >= 4 and self.seq_len // n_heads >= 4:
            patch_size = n_heads
        else:
            for ps in [24, 16, 12, 8]:
                if self.seq_len // ps >= 4:
                    patch_size = ps
                    break
            else:
                patch_size = max(4, self.seq_len // 6)
        stride = patch_size // 2

        self.revin = RevIN(self.n_vars, affine=True)

        # Frequency-domain decomposition
        self.freq_in = self.seq_len // 2 + 1
        self.disentangler = FrequencyDisentangler(self.freq_in)

        # Seasonal frequency branch: ReIm MLP extrapolation
        total_len = self.seq_len + self.pred_len
        self.target_freq = total_len // 2 + 1
        self.reim_mlp = ReImMLP(self.freq_in, self.target_freq, d_hidden=min(d_model, 48))

        # Trend branch: iFFT → Linear
        self.trend_linear = nn.Linear(self.seq_len, self.pred_len)

        # Time branch: PatchMixer on raw input
        self.patch_mixer = PatchMixer(
            self.seq_len, self.pred_len,
            patch_size=patch_size, stride=stride,
            d_model=d_model, n_layers=n_layers,
            dropout=dropout,
        )

        # Three-stream fusion: time, freq_seasonal, trend
        self.fusion_logits = nn.Parameter(torch.zeros(self.pred_len, 3))
        with torch.no_grad():
            self.fusion_logits[:, 0] = 1.0    # PatchMixer (time)
            self.fusion_logits[:, 1] = 0.0    # Freq seasonal
            self.fusion_logits[:, 2] = 0.5    # Trend

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        # Frequency-domain decomposition
        x_f32 = x_ci.float()
        X_fft = torch.fft.rfft(x_f32, dim=-1)

        with torch.amp.autocast('cuda', enabled=False):
            X_trend_fft, X_season_fft = self.disentangler(X_fft)

            # Seasonal: ReIm MLP extrapolation → iFFT
            Y_season_fft = self.reim_mlp(X_season_fft)
            total_len = self.seq_len + self.pred_len
            y_season_full = torch.fft.irfft(Y_season_fft, n=total_len, dim=-1)
            y_freq = y_season_full[:, self.seq_len:].to(x_ci.dtype)

        # Trend: iFFT → Linear
        x_trend = torch.fft.irfft(X_trend_fft, n=self.seq_len, dim=-1).to(x_ci.dtype)
        y_trend = self.trend_linear(x_trend)

        # Time: PatchMixer on raw input
        y_time = self.patch_mixer(x_ci)

        # Fusion
        gate = torch.softmax(self.fusion_logits, dim=-1)
        y = gate[:, 0] * y_time + gate[:, 1] * y_freq + gate[:, 2] * y_trend

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
