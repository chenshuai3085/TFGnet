"""
TFGNet v7: Patch-Aligned Time-Frequency Network with Codebook and Reconstruction Alignment

Key innovations over v6:
  1. Patch-based processing (foundation of SOTA methods like xPatch, DTAF, ReCast)
     - Input → patches → embedding → branch processing → fusion → prediction
  2. Patch-level frequency differencing (from DTAF, WWW 2026)
     - Captures spectral evolution across patches (non-stationarity handling)
  3. VQ Codebook for recurring local patterns (from ReCast, AAAI 2026)
     - Quantizes patches into discrete codewords; dual-path (quantized + residual)
     - EMA-based codebook updating for distribution adaptation
  4. Reconstruction alignment auxiliary loss (from TimeAlign, ICLR 2026)
     - Auxiliary reconstruction branch forces preservation of high-frequency details
     - Global alignment reduces distributional discrepancy

Compared against published baselines: xPatch, RAFT, AMD, MOMENT, TimeMixer,
iTransformer, TimesNet, PatchTST, DLinear.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np


# ====================== Building Blocks ======================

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
        self.kernel_size = kernel_size
        padding = (kernel_size - 1) // 2
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=padding)

    def forward(self, x):
        # x: [B, T, C]
        trend = self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)
        seasonal = x - trend
        return seasonal, trend


class PatchEmbedding(nn.Module):
    """Segment time series into patches and embed them."""
    def __init__(self, seq_len, patch_len, stride, d_model, dropout=0.1):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.n_patches = (seq_len - patch_len) // stride + 1

        self.proj = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        Args: x [B, T, C] (channel-independent: process each variable separately)
        Returns: patches [B, C, N, D] where N=n_patches, D=d_model
        """
        B, T, C = x.shape
        # Unfold into patches: [B, C, T] -> [B, C, N, P]
        x_perm = x.permute(0, 2, 1)  # [B, C, T]
        patches = x_perm.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        # patches: [B, C, N, patch_len]

        # Embed patches
        patches = self.proj(patches)  # [B, C, N, d_model]
        patches = patches + self.pos_embed.unsqueeze(0)  # broadcast over B and C
        patches = self.dropout(patches)
        return patches


# ====================== Time Branch: DLinear + Patch Temporal Attention ======================

class PatchTimeBranch(nn.Module):
    """
    Time-domain processing at patch level.

    Components:
    1. DLinear: Per-channel linear projection (reliable baseline prediction)
    2. Temporal gradient features within patches (1st/2nd order diffs)
    3. Patch-level self-attention (captures inter-patch temporal dependencies)
    """
    def __init__(self, seq_len, pred_len, n_patches, d_model, n_heads=4, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len

        # DLinear: direct per-channel linear prediction
        self.linear_seasonal = nn.Linear(seq_len, pred_len)
        self.linear_trend = nn.Linear(seq_len, pred_len)

        # Temporal gradient conv (operates on patch embeddings)
        self.grad_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model // 4),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=1),
        )
        self.grad_norm = nn.LayerNorm(d_model)

        # Patch-level self-attention
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.attn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.ffn_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, patch_embed, seasonal, trend):
        """
        Args:
            patch_embed: [B, C, N, D] patch embeddings
            seasonal: [B, T, C] seasonal component
            trend: [B, T, C] trend component
        Returns:
            time_feat: [B, C, N, D] temporal features
            y_linear: [B, H, C] DLinear prediction
        """
        B, C, N, D = patch_embed.shape

        # DLinear prediction
        y_s = self.linear_seasonal(seasonal.permute(0, 2, 1)).permute(0, 2, 1)
        y_t = self.linear_trend(trend.permute(0, 2, 1)).permute(0, 2, 1)
        y_linear = y_s + y_t  # [B, H, C]

        # Temporal gradient processing on patch embeddings
        x = patch_embed.reshape(B * C, N, D)  # [B*C, N, D]

        # Compute inter-patch gradients (1st order diff)
        grad = x[:, 1:, :] - x[:, :-1, :]  # [B*C, N-1, D]
        grad = F.pad(grad, (0, 0, 0, 1), mode='constant', value=0)  # pad to N

        # Process gradients with depthwise-separable conv
        grad_conv = self.grad_conv(grad.permute(0, 2, 1)).permute(0, 2, 1)  # [B*C, N, D]
        x = self.grad_norm(x + grad_conv)  # [B*C, N, D]

        # Patch-level self-attention
        attn_out, _ = self.attn(x, x, x)
        x = self.attn_norm(x + self.dropout(attn_out))
        x = self.ffn_norm(x + self.dropout(self.ffn(x)))

        time_feat = x.reshape(B, C, N, D)
        return time_feat, y_linear


# ====================== Frequency Branch: Patch-Level FFT + Spectral Differencing ======================

class PatchFreqBranch(nn.Module):
    """
    Frequency-domain processing at patch level.

    Key innovation: Frequency differencing between consecutive patches
    (inspired by DTAF, AAAI 2026) captures spectral evolution/non-stationarity.

    Components:
    1. Patch-level FFT: per-patch spectrum analysis
    2. Spectral differencing: captures how frequency content evolves across patches
    3. Multi-scale spectral MLP: processes frequency features at multiple resolutions
    """
    def __init__(self, patch_len, n_patches, d_model, dropout=0.1):
        super().__init__()
        self.patch_len = patch_len
        freq_dim = patch_len // 2 + 1

        # Spectrum embedding (real + imaginary parts)
        self.real_proj = nn.Linear(freq_dim, d_model // 2)
        self.imag_proj = nn.Linear(freq_dim, d_model // 2)

        # Spectral differencing processor
        self.diff_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Gated combination of static spectrum and spectral evolution
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        self.out_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, patches_raw):
        """
        Args:
            patches_raw: [B, C, N, P] raw patch values (before embedding)
        Returns:
            freq_feat: [B, C, N, D] frequency features
        """
        B, C, N, P = patches_raw.shape

        # Patch-level FFT
        x_flat = patches_raw.reshape(B * C, N, P).float()
        X_freq = torch.fft.rfft(x_flat, dim=-1)  # [B*C, N, freq_dim]

        # Embed real and imaginary parts
        h_real = self.real_proj(X_freq.real)  # [B*C, N, D//2]
        h_imag = self.imag_proj(X_freq.imag)  # [B*C, N, D//2]
        h_spec = torch.cat([h_real, h_imag], dim=-1)  # [B*C, N, D]

        # Spectral differencing: captures frequency evolution between patches
        spec_diff = h_spec[:, 1:, :] - h_spec[:, :-1, :]  # [B*C, N-1, D]
        spec_diff = F.pad(spec_diff, (0, 0, 1, 0), mode='constant', value=0)  # pad first
        spec_diff = self.diff_proj(spec_diff)  # [B*C, N, D]

        # Gated fusion of static spectrum and spectral evolution
        gate_input = torch.cat([h_spec, spec_diff], dim=-1)  # [B*C, N, 2D]
        g = self.gate(gate_input)  # [B*C, N, D]
        h = g * h_spec + (1 - g) * spec_diff

        # Output projection with residual
        h = self.norm(h_spec + self.out_proj(h))

        freq_feat = h.reshape(B, C, N, -1)
        return freq_feat


# ====================== VQ Codebook Module ======================

class VQCodebook(nn.Module):
    """
    Vector Quantization Codebook for capturing recurring local patterns.
    Inspired by ReCast (AAAI 2026).

    Each patch embedding is matched to the nearest codebook entry.
    Dual-path: quantized features (regular patterns) + residual (irregular variations).
    EMA-based codebook updating for distribution adaptation.
    """
    def __init__(self, n_codes, d_model, commitment_weight=0.25, ema_decay=0.99):
        super().__init__()
        self.n_codes = n_codes
        self.d_model = d_model
        self.commitment_weight = commitment_weight
        self.ema_decay = ema_decay

        # Codebook entries
        self.codebook = nn.Parameter(torch.randn(n_codes, d_model) * 0.02)

        # EMA tracking
        self.register_buffer('ema_count', torch.ones(n_codes))
        self.register_buffer('ema_weight', self.codebook.data.clone())

        # Residual processing
        self.residual_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # Fusion gate
        self.fusion_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        """
        Args:
            x: [B*C, N, D] patch embeddings
        Returns:
            fused: [B*C, N, D] codebook-enhanced features
            vq_loss: scalar commitment loss
        """
        BC, N, D = x.shape

        # Flatten for quantization
        x_flat = x.reshape(-1, D)  # [BC*N, D]

        # Find nearest codebook entries
        dists = torch.cdist(x_flat, self.codebook)  # [BC*N, K]
        indices = dists.argmin(dim=-1)  # [BC*N]
        quantized = self.codebook[indices]  # [BC*N, D]

        # Commitment loss
        vq_loss = self.commitment_weight * F.mse_loss(x_flat.detach(), quantized) + \
                  F.mse_loss(x_flat, quantized.detach())

        # Straight-through estimator
        quantized_st = x_flat + (quantized - x_flat).detach()
        quantized_st = quantized_st.reshape(BC, N, D)

        # EMA codebook update
        if self.training:
            self._ema_update(x_flat.detach(), indices)

        # Residual: what the codebook doesn't capture
        residual = x - quantized_st  # [BC, N, D]
        residual_feat = self.residual_proj(residual)

        # Gated fusion of quantized + residual
        gate = self.fusion_gate(torch.cat([quantized_st, residual_feat], dim=-1))
        fused = gate * quantized_st + (1 - gate) * residual_feat
        fused = self.norm(x + fused)  # residual connection to input

        return fused, vq_loss

    @torch.no_grad()
    def _ema_update(self, x_flat, indices):
        """EMA-based codebook update for distribution adaptation."""
        # Count assignments
        one_hot = F.one_hot(indices, self.n_codes).float()  # [BC*N, K]
        counts = one_hot.sum(0)  # [K]
        sums = one_hot.T @ x_flat  # [K, D]

        # EMA update
        self.ema_count = self.ema_decay * self.ema_count + (1 - self.ema_decay) * counts
        self.ema_weight = self.ema_decay * self.ema_weight + (1 - self.ema_decay) * sums

        # Laplace smoothing
        n = self.ema_count.sum()
        count_smoothed = (self.ema_count + 1e-5) / (n + self.n_codes * 1e-5) * n

        # Update codebook
        self.codebook.data = self.ema_weight / count_smoothed.unsqueeze(1)


# ====================== Gated Fusion Module ======================

class GatedFusion(nn.Module):
    """
    Three-stream gated fusion of time, frequency, and codebook features.
    Cross-attention between time and frequency for mutual enhancement,
    then gated combination with codebook features.
    """
    def __init__(self, d_model, n_heads=4, dropout=0.1):
        super().__init__()
        # Cross-attention: time attends to freq
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(d_model)

        # Three-stream fusion
        self.fuse_proj = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.fuse_norm = nn.LayerNorm(d_model)

    def forward(self, time_feat, freq_feat, code_feat):
        """
        Args: all [B*C, N, D]
        Returns: fused [B*C, N, D]
        """
        # Cross-attention: time features enhanced by freq
        enhanced, _ = self.cross_attn(time_feat, freq_feat, freq_feat)
        enhanced = self.cross_norm(time_feat + enhanced)

        # Three-stream concatenation and fusion
        combined = torch.cat([enhanced, freq_feat, code_feat], dim=-1)
        fused = self.fuse_proj(combined)
        fused = self.fuse_norm(fused + time_feat)  # residual to time branch

        return fused


# ====================== Prediction and Reconstruction Heads ======================

class PredictionHead(nn.Module):
    """Flatten patches and project to prediction length."""
    def __init__(self, n_patches, d_model, pred_len, dropout=0.1):
        super().__init__()
        self.flatten_proj = nn.Sequential(
            nn.Linear(n_patches * d_model, pred_len),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        """
        Args: x [B, C, N, D]
        Returns: y [B, H, C]
        """
        B, C, N, D = x.shape
        x_flat = x.reshape(B, C, N * D)  # [B, C, N*D]
        y = self.flatten_proj(x_flat)  # [B, C, H]
        return y.permute(0, 2, 1)  # [B, H, C]


class ReconstructionHead(nn.Module):
    """
    Auxiliary reconstruction head (from TimeAlign, ICLR 2026).
    Forces the learned representations to preserve fine-grained details
    by reconstructing the original input from the fused features.
    """
    def __init__(self, n_patches, d_model, seq_len, dropout=0.1):
        super().__init__()
        self.recon_proj = nn.Sequential(
            nn.Linear(n_patches * d_model, seq_len),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        """
        Args: x [B, C, N, D]
        Returns: x_recon [B, T, C]
        """
        B, C, N, D = x.shape
        x_flat = x.reshape(B, C, N * D)
        x_recon = self.recon_proj(x_flat)  # [B, C, T]
        return x_recon.permute(0, 2, 1)  # [B, T, C]


# ====================== Main Model ======================

class Model(nn.Module):
    """
    TFGNet v7: Patch-Aligned Time-Frequency Network

    Architecture:
    1. RevIN → Series Decomposition → Patching + Embedding
    2. Time Branch: DLinear + patch-level temporal attention
    3. Freq Branch: Patch-level FFT + spectral differencing
    4. VQ Codebook: Discrete pattern capture with dual-path
    5. Gated Fusion: Cross-attention + three-stream gating
    6. Prediction Head: Fused patch features → output
    7. Reconstruction Head (training): Preserves high-freq details via alignment

    Loss = MSE(pred) + λ_recon * L1(recon) + λ_align * align_loss + λ_vq * vq_loss
    """
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in
        self.d_model = getattr(configs, 'd_model', 256)

        # Patch parameters
        self.patch_len = getattr(configs, 'patch_size', 16)
        self.patch_stride = getattr(configs, 'patch_stride', 8)
        self.n_patches = (self.seq_len - self.patch_len) // self.patch_stride + 1

        # Loss weights
        self.lambda_recon = getattr(configs, 'lambda_recon', 0.1)
        self.lambda_align = getattr(configs, 'lambda_align', 0.05)
        self.lambda_vq = getattr(configs, 'lambda_vq', 0.1)

        # RevIN
        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))

        # Series decomposition
        self.decomposition = SeriesDecomposition(
            kernel_size=getattr(configs, 'moving_avg', 25)
        )

        # Patch embedding
        self.patch_embed = PatchEmbedding(
            seq_len=self.seq_len,
            patch_len=self.patch_len,
            stride=self.patch_stride,
            d_model=self.d_model,
            dropout=configs.dropout,
        )

        # Time Branch
        self.time_branch = PatchTimeBranch(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            n_patches=self.n_patches,
            d_model=self.d_model,
            n_heads=min(4, configs.n_heads),
            dropout=configs.dropout,
        )

        # Frequency Branch
        self.freq_branch = PatchFreqBranch(
            patch_len=self.patch_len,
            n_patches=self.n_patches,
            d_model=self.d_model,
            dropout=configs.dropout,
        )

        # VQ Codebook
        n_codes = getattr(configs, 'n_prototypes', 64)
        self.codebook = VQCodebook(
            n_codes=n_codes,
            d_model=self.d_model,
            commitment_weight=0.25,
            ema_decay=0.99,
        )

        # Gated Fusion
        self.fusion = GatedFusion(
            d_model=self.d_model,
            n_heads=min(4, configs.n_heads),
            dropout=configs.dropout,
        )

        # Prediction Heads
        self.pred_head = PredictionHead(
            n_patches=self.n_patches,
            d_model=self.d_model,
            pred_len=self.pred_len,
            dropout=configs.dropout,
        )

        # Reconstruction Head (for alignment loss)
        self.recon_head = ReconstructionHead(
            n_patches=self.n_patches,
            d_model=self.d_model,
            seq_len=self.seq_len,
            dropout=configs.dropout,
        )

        # Branch weight for combining DLinear and fusion predictions
        self.branch_weight = nn.Parameter(torch.tensor([0.7, 0.3]))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        """
        Args:
            x_enc: [B, seq_len, C] input time series
        Returns:
            y_hat: [B, pred_len, C] point prediction
            aux_loss: scalar (recon + alignment + vq losses)
            dummy: scalar 0.0 (compatibility)
        """
        B, T, C = x_enc.shape

        # 1. RevIN normalization
        x_norm = self.revin(x_enc, 'norm')

        # 2. Series decomposition
        seasonal, trend = self.decomposition(x_norm)

        # 3. Patch embedding (from normalized input)
        patch_embed = self.patch_embed(x_norm)  # [B, C, N, D]

        # 4. Get raw patches for frequency branch
        x_perm = x_norm.permute(0, 2, 1)  # [B, C, T]
        patches_raw = x_perm.unfold(dimension=-1, size=self.patch_len, step=self.patch_stride)
        # patches_raw: [B, C, N, P]

        # 5. Time Branch
        time_feat, y_linear = self.time_branch(patch_embed, seasonal, trend)
        # time_feat: [B, C, N, D], y_linear: [B, H, C]

        # 6. Frequency Branch
        freq_feat = self.freq_branch(patches_raw)
        # freq_feat: [B, C, N, D]

        # 7. VQ Codebook
        BC_time = time_feat.reshape(B * C, self.n_patches, self.d_model)
        code_feat, vq_loss = self.codebook(BC_time)
        code_feat = code_feat.reshape(B, C, self.n_patches, self.d_model)

        # 8. Gated Fusion (operate per-channel: reshape to [B*C, N, D])
        time_flat = time_feat.reshape(B * C, self.n_patches, self.d_model)
        freq_flat = freq_feat.reshape(B * C, self.n_patches, self.d_model)
        code_flat = code_feat.reshape(B * C, self.n_patches, self.d_model)

        fused = self.fusion(time_flat, freq_flat, code_flat)
        fused = fused.reshape(B, C, self.n_patches, self.d_model)

        # 9. Prediction
        y_fused = self.pred_head(fused)  # [B, H, C]

        # Combine DLinear and fused predictions
        w = torch.softmax(self.branch_weight, dim=0)
        y_hat = w[0] * y_linear + w[1] * y_fused

        # 10. RevIN denormalization
        y_hat = self.revin(y_hat, 'denorm')

        # 11. Auxiliary losses (only during training)
        aux_loss = torch.tensor(0.0, device=x_enc.device)
        if self.training:
            # Reconstruction alignment
            x_recon = self.recon_head(fused)  # [B, T, C]
            recon_loss = F.l1_loss(x_recon, x_norm)

            # Global alignment: reduce distributional discrepancy
            # between prediction features and reconstruction features
            pred_mean = fused.mean(dim=2)  # [B, C, D]
            recon_feat = self.patch_embed(x_recon)  # [B, C, N, D]
            recon_mean = recon_feat.mean(dim=2)  # [B, C, D]
            align_loss = F.mse_loss(pred_mean, recon_mean.detach())

            aux_loss = (self.lambda_recon * recon_loss +
                       self.lambda_align * align_loss +
                       self.lambda_vq * vq_loss)

        return y_hat, aux_loss, torch.tensor(0.0, device=x_enc.device)
