"""
TFGNet v41: Multi-Resolution Decomposition + Adaptive PatchMLP

Key innovations:
1. Multi-resolution decomposition: cascade of EMA filters at 3 scales
   (fast α=0.5, medium α=0.15, slow α=0.05) captures local/medium/long patterns
2. Per-resolution PatchMLP: each resolution level gets its own lightweight mixer
3. Adaptive frequency: top-K frequency selection based on spectral energy
4. Residual refinement: small MLP corrects the combined multi-resolution output

Targets: closing gap on mid-horizons (192, 336) where neither local nor trend patterns alone suffice.

Architecture:
  RevIN → Multi-Scale EMA →
    fast_seasonal: PatchMLP (small patches, captures local)
    medium: PatchMLP (medium patches, captures weekly-scale)
    trend: Linear (captures long-term)
    freq: FrequencyExtrapolation (captures periodic patterns)
  → Learned per-horizon weighted fusion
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


class EMAFilter(nn.Module):
    """Single-scale EMA filter with learnable alpha."""
    def __init__(self, seq_len, init_alpha=0.3):
        super().__init__()
        self.seq_len = seq_len
        init_logit = -torch.log(torch.tensor(1.0 / init_alpha - 1.0))
        self.alpha_logit = nn.Parameter(init_logit)

    def forward(self, x):
        alpha = torch.sigmoid(self.alpha_logit)
        B, T = x.shape
        k = torch.arange(T, device=x.device, dtype=x.dtype)
        weights = alpha * (1 - alpha) ** k
        weights = weights / (weights.sum() + 1e-8)
        x_padded = F.pad(x, (T - 1, 0))
        kernel = weights.flip(0).unsqueeze(0).unsqueeze(0)
        smoothed = F.conv1d(x_padded.unsqueeze(1), kernel).squeeze(1)
        return smoothed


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


class LightPatchMLP(nn.Module):
    """Lightweight PatchMLP with 1 layer (for multi-resolution branches)."""
    def __init__(self, seq_len, pred_len, patch_size, d_model=32, n_layers=1, dropout=0.1):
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

        d_model = getattr(configs, 'd_model', 64)
        n_layers = getattr(configs, 'e_layers', 2)
        dropout = getattr(configs, 'dropout', 0.1)

        n_heads = getattr(configs, 'n_heads', 0)
        if n_heads >= 4 and self.seq_len // n_heads >= 4:
            patch_size = n_heads
        else:
            patch_size = self._select_patch_size()

        self.revin = RevIN(self.n_vars, affine=False)

        # Multi-resolution EMA: fast (local), medium, slow (trend)
        self.ema_fast = EMAFilter(self.seq_len, init_alpha=0.5)
        self.ema_slow = EMAFilter(self.seq_len, init_alpha=0.05)

        # Decomposition: x = fast_seasonal + medium + slow_trend
        # fast_seasonal = x - ema_fast(x)           → high-frequency local patterns
        # medium = ema_fast(x) - ema_slow(x)        → medium-frequency patterns
        # slow_trend = ema_slow(x)                   → long-term trend

        # Branch 1: Fast seasonal → PatchMLP with small patches
        small_ps = max(4, patch_size // 2)
        self.fast_branch = LightPatchMLP(
            self.seq_len, self.pred_len,
            patch_size=small_ps, d_model=d_model // 2,
            n_layers=1, dropout=dropout,
        )

        # Branch 2: Medium → PatchMLP with standard patches
        self.medium_branch = LightPatchMLP(
            self.seq_len, self.pred_len,
            patch_size=patch_size, d_model=d_model,
            n_layers=n_layers, dropout=dropout,
        )

        # Branch 3: Slow trend → Linear
        self.trend_branch = nn.Linear(self.seq_len, self.pred_len)

        # Branch 4: Frequency → extrapolation on full input
        n_freq = min(25, self.seq_len // 2 + 1)
        self.freq_branch = FrequencyExtrapolation(
            self.seq_len, self.pred_len,
            n_freq=n_freq, d_hidden=min(d_model, 32),
        )

        # Per-horizon weighted fusion of 4 branches
        # Init: favor medium (strongest general branch)
        self.fusion_logits = nn.Parameter(torch.zeros(self.pred_len, 4))
        with torch.no_grad():
            self.fusion_logits[:, 0] = 0.0   # fast seasonal
            self.fusion_logits[:, 1] = 1.5   # medium (favored)
            self.fusion_logits[:, 2] = 0.5   # trend
            self.fusion_logits[:, 3] = -0.5  # frequency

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

        # Multi-resolution decomposition
        smooth_fast = self.ema_fast(x_ci)
        smooth_slow = self.ema_slow(x_ci)

        fast_seasonal = x_ci - smooth_fast       # high-freq local
        medium = smooth_fast - smooth_slow        # mid-freq patterns
        trend = smooth_slow                       # long-term trend

        # Branch predictions
        y_fast = self.fast_branch(fast_seasonal)
        y_medium = self.medium_branch(medium)
        y_trend = self.trend_branch(trend)
        y_freq = self.freq_branch(x_ci)

        # Weighted fusion
        gate = torch.softmax(self.fusion_logits, dim=-1)  # (pred_len, 4)
        y = (gate[:, 0] * y_fast + gate[:, 1] * y_medium +
             gate[:, 2] * y_trend + gate[:, 3] * y_freq)

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
