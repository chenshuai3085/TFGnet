"""
TFGNet v55: Multi-Scale Patching + Latent Decomposition + Freq Branch

Inspired by PatchMLP (AAAI 2025): decompose in latent space, not raw space.
Raw decomposition cannot separate complex temporal patterns effectively.

Architecture:
1. Multi-Scale Patch Embedding: patches at sizes [8, 16, 24] → flatten → d_model
2. Latent Decomposition: AvgPool on embeddings → smooth + residual
3. Smooth latent → MLP → trend prediction
4. Residual latent → MLP → seasonal prediction
5. Full input → Freq branch (ReIm + FreqExtrap) → freq prediction
6. TGB for gradient correction
7. Three-way learnable fusion: trend + seasonal + freq + gradient

Key change: decomposition happens AFTER embedding, so the model can learn
which patterns are smooth vs residual in a more abstract representation space.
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


class MultiScalePatchEmbed(nn.Module):
    """Embed time series at multiple patch scales and concatenate."""
    def __init__(self, seq_len, d_model, patch_sizes=(8, 16, 24)):
        super().__init__()
        self.patch_sizes = []
        self.n_patches_list = []
        self.embeddings = nn.ModuleList()

        total_tokens = 0
        d_per_scale = d_model // len(patch_sizes)

        for ps in patch_sizes:
            n_patches = seq_len // ps
            if n_patches < 2:
                continue
            self.patch_sizes.append(ps)
            self.n_patches_list.append(n_patches)
            self.embeddings.append(nn.Linear(ps, d_per_scale))
            total_tokens += n_patches

        self.total_tokens = total_tokens
        self.d_per_scale = d_per_scale
        self.d_model = d_model

        # Project concatenated multi-scale tokens to unified representation
        self.proj = nn.Linear(total_tokens * d_per_scale, d_model)

    def forward(self, x):
        """
        x: (B, T)
        Returns: (B, d_model)
        """
        B, T = x.shape
        embeddings = []
        for ps, n_p, embed in zip(self.patch_sizes, self.n_patches_list, self.embeddings):
            x_trim = x[:, :n_p * ps]
            patches = x_trim.reshape(B, n_p, ps)
            emb = embed(patches)  # (B, n_p, d_per_scale)
            embeddings.append(emb.reshape(B, -1))  # (B, n_p * d_per_scale)

        cat = torch.cat(embeddings, dim=-1)  # (B, total_tokens * d_per_scale)
        return self.proj(cat)  # (B, d_model)


class LatentDecomp(nn.Module):
    """Decompose latent vectors into smooth and residual components.
    Uses a simple learnable smoothing in latent space."""
    def __init__(self, d_model):
        super().__init__()
        self.smooth = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Tanh(),
        )

    def forward(self, z):
        """
        z: (B, d_model)
        Returns: smooth (B, d_model), residual (B, d_model)
        """
        smooth = self.smooth(z)
        residual = z - smooth
        return smooth, residual


class ReImBlock(nn.Module):
    """Process real and imaginary parts with shared MLP weights."""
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
    """Top-K frequency extrapolation."""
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


class TemporalGradientBlock(nn.Module):
    """Temporal gradient residual correction."""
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
        dropout = getattr(configs, 'dropout', 0.1)

        self.freq_len = self.seq_len // 2 + 1
        self.target_freq_len = self.pred_len // 2 + 1

        self.revin = RevIN(self.n_vars, affine=False)

        # Multi-scale patch embedding
        self.mpe = MultiScalePatchEmbed(
            self.seq_len, d_model,
            patch_sizes=(8, 16, 24),
        )

        # Latent decomposition
        self.latent_decomp = LatentDecomp(d_model)

        # Trend prediction (smooth latent → pred_len)
        self.trend_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, self.pred_len),
        )

        # Seasonal prediction (residual latent → pred_len)
        self.season_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, self.pred_len),
        )

        # Frequency branch (on full input, as in v46)
        self.reim_block = ReImBlock(
            self.freq_len, self.target_freq_len,
            d_hidden=min(d_model, 64),
        )
        n_freq = min(25, self.seq_len // 2 + 1)
        self.freq_extrap = FrequencyExtrapolation(
            self.seq_len, self.pred_len,
            n_freq=n_freq, d_hidden=min(d_model, 32),
        )
        self.freq_gate = nn.Parameter(torch.zeros(self.pred_len))

        # TGB
        self.tgb = TemporalGradientBlock(
            self.seq_len, self.pred_len,
            d_hidden=min(32, d_model // 2),
        )

        # Three-way fusion: trend + seasonal + freq
        # Use softmax gate for 3 branches
        self.fusion_gate = nn.Parameter(torch.zeros(3, self.pred_len))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        # Multi-scale patch embedding
        z = self.mpe(x_ci)  # (BC, d_model)

        # Latent decomposition
        z_smooth, z_residual = self.latent_decomp(z)

        # Trend from smooth latent
        y_trend = self.trend_head(z_smooth)  # (BC, pred_len)

        # Seasonal from residual latent
        y_season_latent = self.season_head(z_residual)  # (BC, pred_len)

        # Frequency branch (on raw input)
        x_f32 = x_ci.float()
        X_freq = torch.fft.rfft(x_f32, dim=-1)
        Y_freq = self.reim_block(X_freq)
        y_reim = torch.fft.irfft(Y_freq, n=self.pred_len, dim=-1)
        y_extrap = self.freq_extrap(x_ci)
        fg = torch.sigmoid(self.freq_gate)
        y_freq = fg * y_reim + (1 - fg) * y_extrap

        # TGB
        y_gradient = self.tgb(x_ci)

        # Three-way fusion + gradient correction
        gate = torch.softmax(self.fusion_gate, dim=0)  # (3, pred_len)
        y = 2.0 * (gate[0] * y_trend + gate[1] * y_season_latent + gate[2] * y_freq) + y_gradient

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
