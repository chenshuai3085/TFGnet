"""
TFGNet v140: Faithful PatchMLP reproduction + lightweight freq enhancement

Close reproduction of PatchMLP (AAAI 2025) architecture:
- Multi-Scale Patch Embedding
- Latent AvgPool decomposition (smooth/residual in embedding space)
- Intra-Variable MLP (temporal) + Inter-Variable MLP (dot product)
- Single-path: no FFT disentangler, no TGB

Plus minimal frequency enhancement:
- Just FrequencyExtrapolation as a residual (small, proven useful)

This tests whether PatchMLP's architecture is inherently better than
v105's approach, controlling for our freq enhancement.

~140K params.
"""

import math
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


class MultiScalePatchEmbed(nn.Module):
    """PatchMLP-style multi-scale: each scale embedded, then flattened to 1×d_model."""
    def __init__(self, seq_len, d_model, patch_sizes):
        super().__init__()
        self.patch_sizes = patch_sizes
        self.embeddings = nn.ModuleList()
        dims = []
        for ps in patch_sizes:
            n_p = seq_len // ps
            d_scale = n_p * ps  # flatten dimension after embedding
            self.embeddings.append(nn.Linear(ps, d_model))
            dims.append(n_p)
        self.n_patches = dims  # number of patches per scale
        self.total_tokens = sum(dims)

    def forward(self, x):
        B, T = x.shape
        all_patches = []
        for i, ps in enumerate(self.patch_sizes):
            n_p = self.n_patches[i]
            x_trim = x[:, :n_p * ps]
            patches = x_trim.reshape(B, n_p, ps)
            embedded = self.embeddings[i](patches)
            all_patches.append(embedded)
        return torch.cat(all_patches, dim=1)  # (B, total_tokens, d_model)


class MLPBlock(nn.Module):
    """Combined Intra-Variable + Inter-Variable MLP with dot product."""
    def __init__(self, n_tokens, d_model, n_vars, dropout=0.1):
        super().__init__()
        # Intra-variable: temporal mixing
        self.norm1 = nn.LayerNorm(d_model)
        self.token_mix = nn.Sequential(
            nn.Linear(n_tokens, n_tokens),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Intra-variable: feature mixing
        self.norm2 = nn.LayerNorm(d_model)
        self.feature_mix = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        # Inter-variable: cross-variable with dot product
        self.inter_norm = nn.LayerNorm(d_model)
        self.inter_mlp = nn.Sequential(
            nn.Linear(n_vars, n_vars),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x, B, C):
        """x: (BC, N, D), B and C for reshaping to do inter-var."""
        # Intra-variable token mixing
        h = self.norm1(x)
        h = self.token_mix(h.transpose(-1, -2)).transpose(-1, -2)
        x = x + h

        # Intra-variable feature mixing
        h = self.norm2(x)
        h = self.feature_mix(h)
        x_intra = x + h

        # Inter-variable: dot product interaction
        N, D = x_intra.shape[1], x_intra.shape[2]
        x_4d = x_intra.reshape(B, C, N, D)
        x_orig_4d = x.reshape(B, C, N, D)
        # Process across variable dimension
        h_inter = x_4d.permute(0, 2, 3, 1)  # (B, N, D, C)
        h_inter = self.inter_mlp(h_inter)    # (B, N, D, C)
        h_inter = h_inter.permute(0, 3, 1, 2)  # (B, C, N, D)
        # Dot product: multiplicative modulation
        x_4d = x_4d + h_inter * x_orig_4d
        x = self.inter_norm(x_4d.reshape(B * C, N, D))

        return x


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
        return y_full[:, self.seq_len:]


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
        base_ps = self._select_patch_size()
        if n_heads >= 4 and self.seq_len // n_heads >= 4:
            base_ps = n_heads

        # Multi-scale: base and half
        patch_sizes = [base_ps]
        half_ps = base_ps // 2
        if half_ps >= 4 and self.seq_len // half_ps >= 4:
            patch_sizes.append(half_ps)

        self.revin = RevIN(self.n_vars, affine=False)

        # Multi-Scale Patch Embedding
        self.mpe = MultiScalePatchEmbed(self.seq_len, d_model, patch_sizes)
        total_tokens = self.mpe.total_tokens

        # Latent decomposition
        self.avg_pool = nn.AvgPool1d(kernel_size=3, stride=1, padding=1)

        # Smooth branch MLP layers
        self.smooth_mlps = nn.ModuleList([
            MLPBlock(total_tokens, d_model, self.n_vars, dropout)
            for _ in range(n_layers)
        ])

        # Residual branch MLP layers
        self.residual_mlps = nn.ModuleList([
            MLPBlock(total_tokens, d_model, self.n_vars, dropout)
            for _ in range(n_layers)
        ])

        # Predictors
        n_out = max(1, (self.pred_len + base_ps - 1) // base_ps)
        self.smooth_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, base_ps),
        )
        self.smooth_temporal = nn.Linear(total_tokens, n_out)

        self.residual_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, base_ps),
        )
        self.residual_temporal = nn.Linear(total_tokens, n_out)

        self.n_out = n_out
        self.base_ps = base_ps

        # Lightweight frequency residual
        n_freq = min(25, self.seq_len // 2 + 1)
        self.freq_extrap = FrequencyExtrapolation(
            self.seq_len, self.pred_len,
            n_freq=n_freq, d_hidden=min(d_model, 32),
        )
        self.freq_scale = nn.Parameter(torch.tensor(0.1))

        # Linear baseline
        self.trend_linear = nn.Linear(self.seq_len, self.pred_len)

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

        # Multi-Scale Patch Embedding
        h = self.mpe(x_ci)  # (BC, N, D)

        # Latent-space decomposition
        N, D = h.shape[1], h.shape[2]
        h_t = h.permute(0, 2, 1)  # (BC, D, N)
        h_smooth_t = self.avg_pool(h_t)  # (BC, D, N)
        h_smooth = h_smooth_t.permute(0, 2, 1)
        h_residual = h - h_smooth

        # Smooth branch
        h_s = h_smooth
        for mlp in self.smooth_mlps:
            h_s = mlp(h_s, B, C)
        h_s = self.smooth_temporal(h_s.permute(0, 2, 1)).permute(0, 2, 1)
        y_smooth = self.smooth_head(h_s).reshape(B * C, -1)[:, :self.pred_len]

        # Residual branch
        h_r = h_residual
        for mlp in self.residual_mlps:
            h_r = mlp(h_r, B, C)
        h_r = self.residual_temporal(h_r.permute(0, 2, 1)).permute(0, 2, 1)
        y_residual = self.residual_head(h_r).reshape(B * C, -1)[:, :self.pred_len]

        # Linear baseline + PatchMLP prediction + freq residual
        y_linear = self.trend_linear(x_ci)
        y_freq = self.freq_extrap(x_ci)

        y = y_smooth + y_residual + y_linear + self.freq_scale * y_freq

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
