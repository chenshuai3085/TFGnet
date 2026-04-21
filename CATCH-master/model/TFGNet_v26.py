"""
TFGNet v26: Patch-Spectral Dual-Branch Network

Upgrades the backbone from DLinear (single linear) to Patch-MLP
(patch tokenization + MLP mixer). This captures local temporal patterns
that a single flat linear layer completely misses.

Time Branch (Patch-MLP):
  - Non-overlapping patches: [T] → [n_patches, patch_size]
  - Patch embedding: Linear(patch_size → d_model)
  - N MLP mixer blocks: token mixing + channel mixing with residuals
  - Efficient prediction head: temporal projection + patch decoding

Frequency Branch (Spectral Residual):
  - FFT → learnable spectral filter → project to prediction → additive residual

Gradient Branch:
  - 1st/2nd order temporal differences → Conv enhance → project → residual

Architecture:
  RevIN → CI → Decompose →
    Seasonal: PatchMLP(seasonal) + spectral_residual(seasonal)
    Trend: Linear(trend)
    Gradient: velocity + acceleration → Conv → project → residual
    y = y_seasonal + y_trend + scale * grad_residual
  → RevIN denorm

Why Patch-MLP over DLinear:
  - PatchTST showed patching captures local structure crucial for forecasting
  - MLP mixing replaces attention — same capacity, less compute
  - Each patch sees a local window (e.g., 16h) → detects local shape patterns
  - Cross-patch mixing → understands how patterns evolve across windows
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
    """MLP-Mixer block: token mixing + channel mixing."""
    def __init__(self, n_tokens, d_model, dropout=0.1):
        super().__init__()
        # Token mixing: mix information across patches
        self.norm1 = nn.LayerNorm(d_model)
        self.token_mix = nn.Sequential(
            nn.Linear(n_tokens, n_tokens),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Channel mixing: process features within each patch
        self.norm2 = nn.LayerNorm(d_model)
        self.channel_mix = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # x: [B, n_tokens, d_model]
        # Token mixing
        h = self.norm1(x)
        h = self.token_mix(h.transpose(-1, -2)).transpose(-1, -2)
        x = x + h
        # Channel mixing
        h = self.norm2(x)
        h = self.channel_mix(h)
        x = x + h
        return x


class PatchMLP(nn.Module):
    """Patch-based MLP for time series prediction."""
    def __init__(self, seq_len, pred_len, patch_size=16, d_model=64, n_layers=2, dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        self.pred_len = pred_len

        self.n_patches = seq_len // patch_size
        self.n_out_patches = max(1, (pred_len + patch_size - 1) // patch_size)

        # Patch embedding
        self.patch_embed = nn.Linear(patch_size, d_model)

        # Mixer blocks
        self.mixer = nn.ModuleList([
            MixerBlock(self.n_patches, d_model, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

        # Prediction head: temporal projection + patch decoding
        self.temporal_proj = nn.Linear(self.n_patches, self.n_out_patches)
        self.patch_decode = nn.Linear(d_model, patch_size)

    def forward(self, x):
        B, T = x.shape
        # Patchify: [B, T] → [B, n_patches, patch_size]
        x_trim = x[:, :self.n_patches * self.patch_size]
        patches = x_trim.reshape(B, self.n_patches, self.patch_size)

        # Embed patches
        h = self.patch_embed(patches)  # [B, n_patches, d_model]

        # Mix
        for block in self.mixer:
            h = block(h)
        h = self.norm(h)

        # Predict: project to output patches, then decode
        h = self.temporal_proj(h.permute(0, 2, 1)).permute(0, 2, 1)  # [B, n_out, d]
        y_patches = self.patch_decode(h)  # [B, n_out, patch_size]
        y = y_patches.reshape(B, -1)[:, :self.pred_len]
        return y


class SpectralResidualBranch(nn.Module):
    """Frequency-domain residual prediction."""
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
    """Temporal gradient features for shape-aware correction."""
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

        # Patch size: use n_heads as hint if reasonable, else auto-select
        n_heads = getattr(configs, 'n_heads', 0)
        if n_heads >= 4 and self.seq_len // n_heads >= 4:
            patch_size = n_heads
        else:
            patch_size = self._select_patch_size()
        self.patch_size = patch_size

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))
        self.decomposition = SeriesDecomposition(kernel_size=moving_avg)

        # Time branch: Patch-MLP for seasonal
        self.patch_mlp = PatchMLP(
            self.seq_len, self.pred_len,
            patch_size=patch_size,
            d_model=d_model,
            n_layers=n_layers,
            dropout=dropout,
        )

        # Frequency branch: spectral residual
        self.spectral_branch = SpectralResidualBranch(
            self.seq_len, self.pred_len, d_hidden=min(d_model, 32)
        )
        self.spectral_scale = nn.Parameter(torch.tensor(0.5))

        # Trend: linear
        self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

        # Gradient residual
        self.gradient_branch = TemporalGradientBranch(
            self.seq_len, self.pred_len, d_hidden=min(d_model, 32)
        )
        self.grad_scale = nn.Parameter(torch.tensor(0.0))

    def _select_patch_size(self):
        T = self.seq_len
        # Choose patch size that gives 4-20 patches
        for ps in [24, 16, 12, 8]:
            if T // ps >= 4:
                return ps
        return max(4, T // 6)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        seasonal, trend = self.decomposition(x_ci)

        # Time branch: Patch-MLP on seasonal
        y_patch = self.patch_mlp(seasonal)

        # Frequency branch: spectral residual on seasonal
        y_spectral = self.spectral_branch(seasonal)

        # Fuse time + frequency
        alpha = torch.sigmoid(self.spectral_scale)
        y_seasonal = y_patch + alpha * y_spectral

        # Trend
        y_trend = self.linear_trend(trend)

        # Gradient residual
        y_grad = self.gradient_branch(x_ci)

        y = y_seasonal + y_trend + torch.tanh(self.grad_scale) * y_grad

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
