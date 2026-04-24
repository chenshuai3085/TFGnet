"""
TFGNet v139: PatchMLP-inspired latent decomposition + frequency enhancement

Key changes from v105:
1. Multi-Scale Patch Embedding (MPE): patches at 2-3 scales concatenated
   into a single d_model representation (PatchMLP paper's key innovation)
2. Latent-space decomposition: AvgPool on embedded patches separates
   smooth vs noisy components AFTER embedding (not raw-signal FFT decomp)
3. Dot-product inter-variable interaction: multiplicative cross-variable
   mixing (not additive like v130-v133 which all failed)
4. Keep frequency branch from v105 as enhancement (PatchMLP doesn't have this)

Architecture:
  RevIN → MPE → LatentDecomp → {IntraMLP + InterVarMLP(dot)} → Predict
                                + FreqBranch(seasonal) → adaptive fusion

~160K params.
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
    """Multi-Scale Patch Embedding: embed patches at multiple scales, concatenate."""
    def __init__(self, seq_len, d_model, patch_sizes):
        super().__init__()
        self.patch_sizes = patch_sizes
        self.n_patches_list = []
        self.embeddings = nn.ModuleList()

        total_tokens = 0
        for ps in patch_sizes:
            n_p = seq_len // ps
            self.n_patches_list.append(n_p)
            d_scale = d_model  # same embedding dim per scale
            self.embeddings.append(nn.Linear(ps, d_scale))
            total_tokens += n_p

        self.total_tokens = total_tokens
        # Project concatenated multi-scale tokens to unified d_model
        self.unify = nn.Linear(d_model, d_model)

    def forward(self, x):
        """x: (B, T) -> (B, total_tokens, d_model)"""
        B, T = x.shape
        all_patches = []
        for i, ps in enumerate(self.patch_sizes):
            n_p = self.n_patches_list[i]
            x_trim = x[:, :n_p * ps]
            patches = x_trim.reshape(B, n_p, ps)
            embedded = self.embeddings[i](patches)  # (B, n_p, d_model)
            all_patches.append(embedded)

        # Concatenate along token dimension
        h = torch.cat(all_patches, dim=1)  # (B, total_tokens, d_model)
        h = self.unify(h)
        return h


class LatentDecomposition(nn.Module):
    """Decompose in latent space using AvgPool (PatchMLP style)."""
    def __init__(self, kernel_size=3):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg_pool = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=kernel_size // 2)

    def forward(self, x):
        """x: (B, N, D) -> smooth, residual each (B, N, D)"""
        # Pool along token dimension
        h = x.permute(0, 2, 1)  # (B, D, N)
        smooth = self.avg_pool(h).permute(0, 2, 1)  # (B, N, D)
        residual = x - smooth
        return smooth, residual


class IntraVariableMLP(nn.Module):
    """Temporal MLP: processes tokens within each variable."""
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


class InterVariableMLP(nn.Module):
    """Cross-variable MLP with dot-product interaction (PatchMLP style).

    Key: uses dot product between inter-var output and intra-var input,
    which is multiplicative gating rather than additive mixing.
    This is fundamentally different from v130-v133's additive approaches.
    """
    def __init__(self, d_model, n_vars, dropout=0.1):
        super().__init__()
        self.inter_mlp = nn.Sequential(
            nn.Linear(n_vars, n_vars),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x_intra, x_orig):
        """
        x_intra: output of intra-variable MLP, (B, C, N, D)
        x_orig: input to intra-variable MLP, (B, C, N, D)
        Returns: x_intra modulated by inter-variable interaction
        """
        B, C, N, D = x_intra.shape
        # Process across variables in feature dimension
        h = x_intra.permute(0, 2, 3, 1)  # (B, N, D, C)
        h = self.inter_mlp(h)  # (B, N, D, C)
        h = h.permute(0, 3, 1, 2)  # (B, C, N, D)
        # Dot-product interaction: multiplicative gating
        out = x_intra + h * x_orig  # residual + dot-product modulation
        out = self.norm(out.reshape(B * C, N, D)).reshape(B, C, N, D)
        return out


class ReImBlock(nn.Module):
    def __init__(self, freq_in, freq_out, d_hidden=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(freq_in, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, freq_out),
        )
        nn.init.xavier_uniform_(self.mlp[0].weight, gain=0.5)
        nn.init.xavier_uniform_(self.mlp[2].weight, gain=0.1)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, x_complex):
        with torch.amp.autocast('cuda', enabled=False):
            real_out = self.mlp(x_complex.real.float())
            imag_out = self.mlp(x_complex.imag.float())
        return torch.complex(real_out, imag_out)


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


class AdaptiveGating(nn.Module):
    def __init__(self, pred_len, d_hidden=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, pred_len),
        )
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, stats):
        return self.net(stats)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        d_model = getattr(configs, 'd_model', 64)
        n_layers = getattr(configs, 'e_layers', 2)
        dropout = getattr(configs, 'dropout', 0.1)

        # Multi-scale patch sizes
        n_heads = getattr(configs, 'n_heads', 0)
        base_ps = self._select_patch_size()
        if n_heads >= 4 and self.seq_len // n_heads >= 4:
            base_ps = n_heads

        # 2-3 scales: base, half, and optionally double
        patch_sizes = [base_ps]
        half_ps = base_ps // 2
        if half_ps >= 4 and self.seq_len // half_ps >= 4:
            patch_sizes.append(half_ps)
        double_ps = base_ps * 2
        if self.seq_len // double_ps >= 4:
            patch_sizes.append(double_ps)

        self.revin = RevIN(self.n_vars, affine=False)

        # Multi-Scale Patch Embedding
        self.mpe = MultiScalePatchEmbed(self.seq_len, d_model, patch_sizes)
        total_tokens = self.mpe.total_tokens

        # Latent-space decomposition
        self.latent_decomp = LatentDecomposition(kernel_size=3)

        # Smooth branch: Intra-variable MLP layers
        self.smooth_layers = nn.ModuleList([
            IntraVariableMLP(total_tokens, d_model, dropout)
            for _ in range(n_layers)
        ])
        self.smooth_norm = nn.LayerNorm(d_model)

        # Residual branch: Intra-variable MLP layers
        self.residual_layers = nn.ModuleList([
            IntraVariableMLP(total_tokens, d_model, dropout)
            for _ in range(n_layers)
        ])
        self.residual_norm = nn.LayerNorm(d_model)

        # Inter-variable MLP with dot-product (applied after each branch)
        self.inter_var_smooth = InterVariableMLP(d_model, self.n_vars, dropout)
        self.inter_var_residual = InterVariableMLP(d_model, self.n_vars, dropout)

        # Projection to prediction
        n_out = max(1, (self.pred_len + base_ps - 1) // base_ps)
        self.smooth_proj = nn.Sequential(
            nn.Linear(total_tokens, n_out),
        )
        self.smooth_decode = nn.Linear(d_model, base_ps)
        self.residual_proj = nn.Sequential(
            nn.Linear(total_tokens, n_out),
        )
        self.residual_decode = nn.Linear(d_model, base_ps)
        self.n_out = n_out
        self.base_ps = base_ps

        # Frequency branch (seasonal enhancement from v105)
        self.freq_len = self.seq_len // 2 + 1
        self.target_freq_len = self.pred_len // 2 + 1
        self.reim_block = ReImBlock(
            self.freq_len, self.target_freq_len,
            d_hidden=min(d_model, 64),
        )
        n_freq = min(25, self.freq_len)
        self.freq_extrap = FrequencyExtrapolation(
            self.seq_len, self.pred_len,
            n_freq=n_freq, d_hidden=min(d_model, 32),
        )

        # Adaptive gating
        self.main_gate = AdaptiveGating(self.pred_len, d_hidden=16)
        self.freq_mix_gate = AdaptiveGating(self.pred_len, d_hidden=16)
        self.main_bias = nn.Parameter(torch.zeros(self.pred_len))
        self.freq_bias = nn.Parameter(torch.zeros(self.pred_len))

        # Trend residual (linear baseline)
        self.trend_linear = nn.Linear(self.seq_len, self.pred_len)

    def _select_patch_size(self):
        T = self.seq_len
        for ps in [24, 16, 12, 8]:
            if T // ps >= 4:
                return ps
        return max(4, T // 6)

    def _compute_input_stats(self, x):
        std = x.std(dim=-1, keepdim=True)
        diff = x[:, 1:] - x[:, :-1]
        trend_slope = diff.mean(dim=-1, keepdim=True)
        volatility = diff.std(dim=-1, keepdim=True)
        x_f32 = x.float()
        X_f = torch.fft.rfft(x_f32, dim=-1)
        spectral_energy = X_f.abs().mean(dim=-1, keepdim=True)
        stats = torch.cat([std, trend_slope, volatility, spectral_energy], dim=-1)
        return stats

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)  # (BC, T)

        input_stats = self._compute_input_stats(x_ci)

        # === Multi-Scale Patch Embedding ===
        h = self.mpe(x_ci)  # (BC, total_tokens, d_model)

        # === Latent-space Decomposition ===
        h_smooth, h_residual = self.latent_decomp(h)

        # Reshape for inter-variable processing: (B, C, N, D)
        N, D = h.shape[1], h.shape[2]
        h_smooth_4d = h_smooth.reshape(B, C, N, D)
        h_residual_4d = h_residual.reshape(B, C, N, D)

        # === Smooth branch: intra-variable MLP ===
        h_s = h_smooth  # (BC, N, D)
        for layer in self.smooth_layers:
            h_s = layer(h_s)
        h_s = self.smooth_norm(h_s)

        # Inter-variable with dot-product
        h_s_4d = h_s.reshape(B, C, N, D)
        h_s_4d = self.inter_var_smooth(h_s_4d, h_smooth_4d)
        h_s = h_s_4d.reshape(B * C, N, D)

        # Project smooth to prediction
        h_s = self.smooth_proj(h_s.permute(0, 2, 1)).permute(0, 2, 1)
        y_smooth = self.smooth_decode(h_s).reshape(B * C, -1)[:, :self.pred_len]

        # === Residual branch: intra-variable MLP ===
        h_r = h_residual  # (BC, N, D)
        for layer in self.residual_layers:
            h_r = layer(h_r)
        h_r = self.residual_norm(h_r)

        # Inter-variable with dot-product
        h_r_4d = h_r.reshape(B, C, N, D)
        h_r_4d = self.inter_var_residual(h_r_4d, h_residual_4d)
        h_r = h_r_4d.reshape(B * C, N, D)

        # Project residual to prediction
        h_r = self.residual_proj(h_r.permute(0, 2, 1)).permute(0, 2, 1)
        y_residual = self.residual_decode(h_r).reshape(B * C, -1)[:, :self.pred_len]

        # Combine smooth + residual
        y_main = y_smooth + y_residual

        # === Frequency branch (seasonal enhancement) ===
        x_f32 = x_ci.float()
        X_freq = torch.fft.rfft(x_f32, dim=-1)
        Y_freq = self.reim_block(X_freq)
        y_reim = torch.fft.irfft(Y_freq, n=self.pred_len, dim=-1)
        y_extrap = self.freq_extrap(x_ci)

        fg = torch.sigmoid(self.freq_mix_gate(input_stats) + self.freq_bias)
        y_freq = fg * y_reim + (1 - fg) * y_extrap

        # === Adaptive fusion: main + freq + trend_linear ===
        y_trend_res = self.trend_linear(x_ci)

        alpha = torch.sigmoid(self.main_gate(input_stats) + self.main_bias)
        y = alpha * (y_main + y_trend_res) + (1 - alpha) * y_freq

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
