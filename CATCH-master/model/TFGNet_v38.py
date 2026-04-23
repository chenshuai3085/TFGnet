"""
TFGNet v38: Unified EMA-Patch-Frequency with overlapping patches

Key changes from v33c based on ablation:
- EMA decomposition (alpha=0.3) instead of moving average
- Overlapping patches (stride=patch_size//2) → 2x more patches for richer mixing
- Deeper mixer (3 layers) with gated residuals
- Affine RevIN for better normalization
- Three-stream architecture: PatchMLP(seasonal) + Linear(trend) + Freq(seasonal)
- Softmax fusion gate (learned per-timestep weights)

Designed to improve short-horizon (pred96) performance while maintaining
long-horizon gains from EMA and ATAN_MAE loss.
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


class EMADecomposition(nn.Module):
    def __init__(self, alpha=0.3):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        B, T = x.shape
        alpha = self.alpha

        powers = torch.pow(
            torch.tensor(1.0 - alpha, device=x.device, dtype=torch.double),
            torch.flip(torch.arange(T, device=x.device, dtype=torch.double), dims=(0,))
        )

        weights = powers.clone()
        weights[1:] = weights[1:] * alpha

        x_double = x.double()
        trend = torch.cumsum(x_double * weights.unsqueeze(0), dim=1) / powers.unsqueeze(0)
        trend = trend.to(x.dtype)

        seasonal = x - trend
        return seasonal, trend


class GatedMixerBlock(nn.Module):
    """MLP-Mixer block with gated residual connections."""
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
        self.gate1 = nn.Parameter(torch.zeros(1))

        self.norm2 = nn.LayerNorm(d_model)
        self.channel_mix = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.gate2 = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        h = self.norm1(x)
        h = self.token_mix(h.transpose(-1, -2)).transpose(-1, -2)
        x = x + torch.sigmoid(self.gate1) * h

        h = self.norm2(x)
        h = self.channel_mix(h)
        x = x + torch.sigmoid(self.gate2) * h
        return x


class PatchMixer(nn.Module):
    """Overlapping patch extraction + MLP-Mixer + patch-to-prediction decode."""
    def __init__(self, seq_len, pred_len, patch_size=16, stride=None,
                 d_model=64, n_layers=3, dropout=0.1):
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
            GatedMixerBlock(n_patches, d_model, dropout)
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
        n_layers = getattr(configs, 'e_layers', 3)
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
        self.decomposition = EMADecomposition(alpha=0.3)

        self.patch_mixer = PatchMixer(
            self.seq_len, self.pred_len,
            patch_size=patch_size, stride=stride,
            d_model=d_model, n_layers=n_layers,
            dropout=dropout,
        )

        self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

        n_freq = min(25, self.seq_len // 2 + 1)
        self.freq_branch = FrequencyExtrapolation(
            self.seq_len, self.pred_len,
            n_freq=n_freq,
            d_hidden=min(d_model, 32),
        )

        self.fusion_logits = nn.Parameter(torch.zeros(self.pred_len, 3))
        with torch.no_grad():
            self.fusion_logits[:, 0] = 1.5    # PatchMixer (seasonal)
            self.fusion_logits[:, 1] = 0.5    # Linear (trend)
            self.fusion_logits[:, 2] = -1.0   # Freq (low initial)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        seasonal, trend = self.decomposition(x_ci)

        y_patch = self.patch_mixer(seasonal)
        y_trend = self.linear_trend(trend)
        y_freq = self.freq_branch(seasonal)

        gate = torch.softmax(self.fusion_logits, dim=-1)
        y = gate[:, 0] * y_patch + gate[:, 1] * y_trend + gate[:, 2] * y_freq

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
