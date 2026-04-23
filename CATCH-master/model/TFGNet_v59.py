"""
TFGNet v59: Latent Frequency Processing (MDMLP-EIA inspired)

Fundamentally different from v46. Instead of FFT on raw signal and separate
time/freq branches, this version:
1. Patches the input → token embeddings
2. FFTs the TOKEN SEQUENCE (not raw signal) along temporal dimension
3. FreMLP: complex-valued MLP on latent frequencies
4. IFFTs back to temporal domain
5. Output projection

Key insight from MDMLP-EIA (AAAI 2026): processing frequencies of EMBEDDINGS
captures richer patterns than processing frequencies of raw signals. The
embedding space disentangles features that raw signal space cannot.

Architecture:
- Overlapping patches (stride = patch_size // 2)
- Patch embedding → d_model dim tokens
- FFT along token (temporal) dim → latent frequency space
- FreMLP: shared-weight complex MLP (like ReIm but on embeddings)
- IFFT back → enhanced tokens
- Token-to-pred projection
- Linear shortcut (raw signal → pred_len)
- TGB for gradient correction
- RevIN + CI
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


class PatchEmbedding(nn.Module):
    def __init__(self, seq_len, patch_size, stride, d_model):
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride
        self.n_patches = (seq_len - patch_size) // stride + 1
        self.proj = nn.Linear(patch_size, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        B, T = x.shape
        patches = x.unfold(1, self.patch_size, self.stride)
        return self.norm(self.proj(patches))


class FreMLP(nn.Module):
    """Complex-valued MLP operating on latent frequencies.
    Processes real and imaginary parts with shared weights (like ReIm).
    Applied per-feature-dim across the frequency axis."""
    def __init__(self, n_freq, d_model, d_hidden=None):
        super().__init__()
        if d_hidden is None:
            d_hidden = min(128, n_freq * 2)
        self.mlp = nn.Sequential(
            nn.Linear(n_freq, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, n_freq),
        )
        nn.init.xavier_uniform_(self.mlp[0].weight, gain=0.5)
        nn.init.xavier_uniform_(self.mlp[2].weight, gain=0.1)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, x_complex):
        """x_complex: (B, d_model, n_freq) complex"""
        with torch.amp.autocast('cuda', enabled=False):
            real_out = self.mlp(x_complex.real.float())
            imag_out = self.mlp(x_complex.imag.float())
        return torch.complex(real_out, imag_out)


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


class TemporalGradientBlock(nn.Module):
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
        return self.proj(combined) * self.scale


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
            patch_size = self._select_patch_size()

        stride = patch_size // 2

        # Overlapping patch embedding
        self.patch_embed = PatchEmbedding(self.seq_len, patch_size, stride, d_model)
        n_patches = self.patch_embed.n_patches
        n_freq = n_patches // 2 + 1

        self.revin = RevIN(self.n_vars, affine=False)

        # Time-domain token mixing (pre-FFT)
        self.pre_mixer = MixerBlock(n_patches, d_model, dropout)

        # Latent frequency processing
        self.fremlp = FreMLP(n_freq, d_model)

        # Post-FFT token mixing
        self.post_mixer = MixerBlock(n_patches, d_model, dropout)

        # Output: project tokens to prediction
        self.out_norm = nn.LayerNorm(d_model)
        self.temporal_proj = nn.Linear(n_patches, self.pred_len)
        self.feature_proj = nn.Linear(d_model, 1)

        # Linear shortcut
        self.shortcut = nn.Linear(self.seq_len, self.pred_len)

        # TGB
        self.tgb = TemporalGradientBlock(
            self.seq_len, self.pred_len,
            d_hidden=min(32, d_model // 2),
        )

        # Learnable residual scale
        self.res_scale = nn.Parameter(torch.tensor(0.5))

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

        # Patch embedding: (BC, T) → (BC, N, D)
        tokens = self.patch_embed(x_ci)

        # Pre-mixing in time domain
        tokens = self.pre_mixer(tokens)

        # FFT along token (temporal) dimension: (BC, N, D) → (BC, D, N_freq) complex
        tokens_t = tokens.permute(0, 2, 1)  # (BC, D, N)
        T_freq = torch.fft.rfft(tokens_t.float(), dim=-1)

        # FreMLP: process latent frequencies
        T_freq_out = self.fremlp(T_freq)

        # IFFT back: (BC, D, N_freq) → (BC, D, N)
        tokens_enhanced = torch.fft.irfft(T_freq_out, n=tokens.shape[1], dim=-1)
        tokens_enhanced = tokens_enhanced.permute(0, 2, 1)  # (BC, N, D)

        # Residual: tokens + enhanced
        tokens = tokens + tokens_enhanced

        # Post-mixing
        tokens = self.post_mixer(tokens)

        # Output projection
        tokens = self.out_norm(tokens)
        # Token mixing → pred_len: (BC, N, D) → (BC, pred_len, D) → (BC, pred_len)
        y_main = self.temporal_proj(tokens.permute(0, 2, 1)).permute(0, 2, 1)
        y_main = self.feature_proj(y_main).squeeze(-1)

        # Linear shortcut
        y_short = self.shortcut(x_ci)

        # TGB
        y_gradient = self.tgb(x_ci)

        # Combine
        s = torch.sigmoid(self.res_scale)
        y = s * y_main + (1 - s) * y_short + y_gradient

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
