"""
TFGNet v40: EMA + Codebook-PatchMixer + Frequency Extrapolation

Key innovations over v33c:
1. EMA decomposition (learnable alpha, vectorized via conv1d)
   - xPatch-style, better than fixed-kernel moving average
2. CNN-MLP MixerBlocks: depthwise conv for local + MLP for global token mixing
3. Patch codebook (K=32): learnable prototype patterns stored as a global feature library
   - ReCast-inspired: each patch is matched to its nearest prototype
   - Straight-through gradient for end-to-end training
   - Codebook diversity loss to prevent collapse
4. Frequency branch: top-K FFT -> MLP extrapolation (unchanged from v33c)
5. Time-biased gated fusion across all paths

Architecture:
  RevIN -> EMA Decompose ->
    seasonal: CNN-PatchMLP(codebook-enhanced) + FrequencyExtrapolation -> gated fusion
    trend: Linear projection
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


class EMADecomposition(nn.Module):
    """Vectorized EMA decomposition via causal convolution.

    trend[t] = alpha * x[t] + (1-alpha) * trend[t-1]
    Equivalent to conv1d with kernel w[k] = alpha * (1-alpha)^k.
    Learnable alpha via sigmoid parametrization.
    """
    def __init__(self, seq_len):
        super().__init__()
        self.seq_len = seq_len
        self.alpha_logit = nn.Parameter(torch.tensor(-0.85))  # sigmoid(-0.85) ≈ 0.3

    def forward(self, x):
        B, T = x.shape
        alpha = torch.sigmoid(self.alpha_logit)

        k = torch.arange(T, device=x.device, dtype=x.dtype)
        weights = alpha * (1 - alpha) ** k
        weights = weights / (weights.sum() + 1e-8)

        x_padded = F.pad(x, (T - 1, 0))
        kernel = weights.flip(0).unsqueeze(0).unsqueeze(0)
        trend = F.conv1d(x_padded.unsqueeze(1), kernel).squeeze(1)
        seasonal = x - trend
        return seasonal, trend


class CNNMixerBlock(nn.Module):
    """MixerBlock with CNN-enhanced token mixing.

    Token mixing combines:
    - Depthwise conv1d: captures local inter-patch patterns
    - Linear: captures global inter-patch dependencies
    - Learnable gate balances local vs global
    """
    def __init__(self, n_tokens, d_model, kernel_size=3, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.local_mix = nn.Conv1d(
            d_model, d_model, kernel_size,
            padding=kernel_size // 2, groups=d_model,
        )
        self.global_mix = nn.Sequential(
            nn.Linear(n_tokens, n_tokens),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate = nn.Parameter(torch.tensor(0.0))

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
        local_out = self.local_mix(h.transpose(-1, -2)).transpose(-1, -2)
        global_out = self.global_mix(h.transpose(-1, -2)).transpose(-1, -2)
        g = torch.sigmoid(self.gate)
        h = g * local_out + (1 - g) * global_out
        x = x + h

        h = self.norm2(x)
        h = self.channel_mix(h)
        x = x + h
        return x


class PatchCodebook(nn.Module):
    """Learnable codebook of K prototype patch patterns.

    Each input patch is matched to its nearest codebook entry.
    Straight-through estimator allows gradient flow.
    Diversity loss prevents codebook collapse.
    """
    def __init__(self, K, d_model):
        super().__init__()
        self.K = K
        self.codebook = nn.Parameter(torch.randn(K, d_model) * 0.02)

    def forward(self, patches):
        # patches: (B, N, D)
        B, N, D = patches.shape

        flat = patches.reshape(-1, D)
        dist = torch.cdist(flat.unsqueeze(0), self.codebook.unsqueeze(0)).squeeze(0)
        indices = dist.argmin(dim=-1)

        quantized = F.embedding(indices, self.codebook)
        quantized = quantized.reshape(B, N, D)

        # Straight-through: gradient flows through quantized as if it were patches
        quantized_st = patches + (quantized - patches).detach()

        # Commitment loss
        commit_loss = F.mse_loss(patches, quantized.detach())

        # Codebook diversity loss: negative pairwise distance between codebook entries
        if self.K > 1:
            cb_dist = torch.cdist(self.codebook.unsqueeze(0), self.codebook.unsqueeze(0)).squeeze(0)
            diversity_loss = -cb_dist.mean() * 0.01
        else:
            diversity_loss = torch.tensor(0.0, device=patches.device)

        aux_loss = commit_loss * 0.1 + diversity_loss
        return quantized_st, aux_loss


class PatchMLP(nn.Module):
    """CNN-enhanced PatchMLP with optional codebook quantization."""
    def __init__(self, seq_len, pred_len, patch_size=16, d_model=64,
                 n_layers=2, dropout=0.1, use_codebook=True, K=32):
        super().__init__()
        self.patch_size = patch_size
        self.pred_len = pred_len
        self.n_patches = seq_len // patch_size
        self.n_out_patches = max(1, (pred_len + patch_size - 1) // patch_size)
        self.use_codebook = use_codebook

        self.patch_embed = nn.Linear(patch_size, d_model)

        if use_codebook:
            self.codebook = PatchCodebook(K, d_model)

        conv_kernel = min(3, self.n_patches)
        self.mixer = nn.ModuleList([
            CNNMixerBlock(self.n_patches, d_model, kernel_size=conv_kernel, dropout=dropout)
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

        cb_loss = torch.tensor(0.0, device=x.device)
        if self.use_codebook:
            h, cb_loss = self.codebook(h)

        for block in self.mixer:
            h = block(h)
        h = self.norm(h)
        h = self.temporal_proj(h.permute(0, 2, 1)).permute(0, 2, 1)
        y_patches = self.patch_decode(h)
        y = y_patches.reshape(B, -1)[:, :self.pred_len]
        return y, cb_loss


class FrequencyExtrapolation(nn.Module):
    """Frequency-domain extrapolation (same as v33c)."""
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

        moving_avg = getattr(configs, 'moving_avg', 49)
        d_model = getattr(configs, 'd_model', 64)
        n_layers = getattr(configs, 'e_layers', 2)
        dropout = getattr(configs, 'dropout', 0.1)

        n_heads = getattr(configs, 'n_heads', 0)
        if n_heads >= 4 and self.seq_len // n_heads >= 4:
            patch_size = n_heads
        else:
            patch_size = self._select_patch_size()
        self.patch_size = patch_size

        self.revin = RevIN(self.n_vars, affine=False)
        self.decomposition = EMADecomposition(self.seq_len)

        # Time Branch: codebook-enhanced CNN-PatchMLP
        self.time_branch = PatchMLP(
            self.seq_len, self.pred_len,
            patch_size=patch_size,
            d_model=d_model,
            n_layers=n_layers,
            dropout=dropout,
            use_codebook=True,
            K=32,
        )

        # Frequency Branch
        n_freq = min(25, self.seq_len // 2 + 1)
        self.freq_branch = FrequencyExtrapolation(
            self.seq_len, self.pred_len,
            n_freq=n_freq,
            d_hidden=min(d_model, 32),
        )

        # Time-biased gate: sigmoid(-2) ≈ 0.12, strongly favors time branch
        self.fusion_gate = nn.Parameter(torch.full((self.pred_len,), -2.0))

        # Trend
        self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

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

        seasonal, trend = self.decomposition(x_ci)

        y_time, cb_loss = self.time_branch(seasonal)
        y_freq = self.freq_branch(seasonal)

        gate = torch.sigmoid(self.fusion_gate)
        y_seasonal = gate * y_freq + (1 - gate) * y_time

        y_trend = self.linear_trend(trend)
        y = y_seasonal + y_trend

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, cb_loss, torch.tensor(0.0, device=y.device)
