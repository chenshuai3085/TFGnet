"""
TFGNet v6: Gradient-Spectral-Prototype Network for Multivariate Time Series Forecasting

Fundamental redesign based on paper research:
  1. Time Branch: DLinear + Temporal Gradient Enhancement (replaces iTransformer)
     - Inspired by GFMixer (WWW 2026) TGB: trend + acceleration signals
  2. Frequency Branch: Fourier-Aware Spectral Processing
     - Inspired by GFMixer FAB: learnable freq bases, period-aware processing
  3. Global Context: Evolving Prototype Bank
     - Inspired by DESS (WWW 2026): momentum-updated multi-level prototypes
  4. Fusion: Cross-Modality Residual Fusion
  5. Output: Probabilistic Head (mean + variance)

Compared against published baselines: iTransformer, DLinear, TimesNet, PatchTST, TimeMixer, etc.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np


# ====================== Building Blocks ======================

class RevIN(nn.Module):
    """Reversible Instance Normalization."""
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
    """Moving average based series decomposition."""
    def __init__(self, kernel_size=25):
        super().__init__()
        self.kernel_size = kernel_size
        padding = (kernel_size - 1) // 2
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=padding)

    def forward(self, x):
        # x: [B, T, N]
        trend = self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)
        seasonal = x - trend
        return seasonal, trend


# ====================== Time Branch: DLinear + Temporal Gradients ======================

class GradientLinearBranch(nn.Module):
    """
    DLinear backbone enhanced with Temporal Gradient Block (TGB).

    DLinear: Per-channel linear projection — lightweight, proven strong baseline.
    TGB (from GFMixer, WWW 2026): Extracts trend (1st-order diff) and acceleration
    (2nd-order diff) signals, processes with conv layers and task-adaptive gating.

    The gradient features capture low-amplitude dynamics that linear models and
    frequency-domain methods tend to overlook.
    """
    def __init__(self, seq_len, pred_len, n_vars, d_model, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.d_model = d_model

        # DLinear: separate linear projections for trend and seasonal
        self.linear_seasonal = nn.Linear(seq_len, pred_len)
        self.linear_trend = nn.Linear(seq_len, pred_len)

        # Temporal Gradient Block
        # Process first-order (trend) and second-order (acceleration) differences
        d_half = d_model // 2
        self.trend_conv = nn.Sequential(
            nn.Conv1d(1, d_half, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.accel_conv = nn.Sequential(
            nn.Conv1d(1, d_half, kernel_size=3, padding=1),
            nn.GELU(),
        )

        # Task-adaptive gating: learnable weighting between trend and acceleration
        self.alpha = nn.Parameter(torch.tensor([0.5, 0.5]))

        # Feature projection
        self.feature_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.feature_norm = nn.LayerNorm(d_model)

    def forward(self, seasonal, trend):
        """
        Args:
            seasonal: [B, T, N] seasonal component
            trend: [B, T, N] trend component
        Returns:
            features: [B, N, d_model] gradient-enhanced features for fusion
            y_linear: [B, pred_len, N] DLinear point prediction
        """
        B, T, N = seasonal.shape

        # === DLinear Prediction ===
        y_s = self.linear_seasonal(seasonal.permute(0, 2, 1)).permute(0, 2, 1)  # [B, H, N]
        y_t = self.linear_trend(trend.permute(0, 2, 1)).permute(0, 2, 1)  # [B, H, N]
        y_linear = y_s + y_t  # [B, pred_len, N]

        # === Temporal Gradient Block ===
        x_full = seasonal + trend  # [B, T, N]

        # First-order difference (trend signal)
        trend_signal = x_full[:, 1:, :] - x_full[:, :-1, :]  # [B, T-1, N]
        # Second-order difference (acceleration signal)
        accel_signal = trend_signal[:, 1:, :] - trend_signal[:, :-1, :]  # [B, T-2, N]

        # Pad to same length T-2
        trend_signal = trend_signal[:, 1:, :]  # [B, T-2, N]
        L = T - 2

        # Process per variable: reshape to [B*N, 1, L]
        trend_flat = trend_signal.permute(0, 2, 1).reshape(B * N, 1, L)
        accel_flat = accel_signal.permute(0, 2, 1).reshape(B * N, 1, L)

        trend_feat = self.trend_conv(trend_flat)  # [B*N, d/2, L]
        accel_feat = self.accel_conv(accel_flat)  # [B*N, d/2, L]

        # Global average pool over time dimension
        trend_feat = trend_feat.mean(dim=-1)  # [B*N, d/2]
        accel_feat = accel_feat.mean(dim=-1)  # [B*N, d/2]

        # Task-adaptive gating
        alpha = torch.softmax(self.alpha, dim=0)
        grad_feat = torch.cat([alpha[0] * trend_feat, alpha[1] * accel_feat], dim=-1)  # [B*N, d]
        grad_feat = grad_feat.reshape(B, N, -1)  # [B, N, d_model]

        # Project and normalize
        features = self.feature_proj(grad_feat)
        features = self.feature_norm(features)  # [B, N, d_model]

        return features, y_linear


# ====================== Frequency Branch: Fourier-Aware Processing ======================

class FourierAwareBranch(nn.Module):
    """
    Fourier-Aware Spectral Processing branch.

    Addresses two key problems (from GFMixer, WWW 2026):
    1. Frequency bias: top-K selection overlooks low-amplitude but informative components
    2. Spectral degradation: standard neural transforms distort periodic structures

    Solution:
    - Multi-scale period-aware convolutions to capture patterns at different periodicities
    - Learnable frequency bases for attention modulation (preserves spectral structure)
    - Fourier-modulated cross-variable attention
    """
    def __init__(self, seq_len, pred_len, n_vars, d_model, n_heads=4, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.d_model = d_model

        # Frequency spectrum embedding
        freq_dim = seq_len // 2 + 1  # rfft output length
        self.real_proj = nn.Linear(freq_dim, d_model)
        self.imag_proj = nn.Linear(freq_dim, d_model)

        # Multi-scale period-aware convolutions
        # Different kernel sizes capture different periodic patterns
        period_kernels = [3, 5, 7, 11, 15]
        n_per_kernel = d_model // len(period_kernels)
        remainder = d_model - n_per_kernel * len(period_kernels)
        self.period_convs = nn.ModuleList()
        for i, k in enumerate(period_kernels):
            out_ch = n_per_kernel + (1 if i < remainder else 0)
            self.period_convs.append(
                nn.Conv1d(1, out_ch, kernel_size=k, padding=k // 2)
            )
        self.period_gate = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Sigmoid()
        )

        # Learnable frequency bases for Fourier-Aware Attention
        n_freqs = 16
        self.omega = nn.Parameter(torch.randn(n_freqs) * 0.1)
        self.freq_enc_proj = nn.Linear(2 * n_freqs, d_model)

        # Fourier-Aware Cross-Variable Attention
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

        # Output heads
        self.pred_head = nn.Linear(d_model, pred_len)
        self.feature_proj = nn.Linear(d_model, d_model)
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, x):
        """
        Args:
            x: [B, T, N] seasonal component
        Returns:
            features: [B, N, d_model] spectral features for fusion
            y_freq: [B, pred_len, N] frequency-domain prediction
        """
        B, T, N = x.shape

        # === 1. FFT Spectrum Processing ===
        x_perm = x.permute(0, 2, 1).float()  # [B, N, T]
        X_freq = torch.fft.rfft(x_perm, dim=-1)  # [B, N, T//2+1] complex

        # ReIm-style separate processing (from FreDN / TFGNet v1)
        h_real = self.real_proj(X_freq.real)  # [B, N, d_model]
        h_imag = self.imag_proj(X_freq.imag)  # [B, N, d_model]
        h_freq = h_real + h_imag  # [B, N, d_model]

        # === 2. Multi-Scale Period-Aware Processing ===
        x_flat = x_perm.reshape(B * N, 1, T)  # [B*N, 1, T]
        period_feats = []
        for conv in self.period_convs:
            pf = conv(x_flat)  # [B*N, out_ch, T]
            period_feats.append(pf.mean(dim=-1))  # pool over time -> [B*N, out_ch]

        multi_period = torch.cat(period_feats, dim=-1)  # [B*N, d_model]
        multi_period = multi_period.reshape(B, N, -1)  # [B, N, d_model]

        # Gate: adaptively combine spectral and period-aware features
        gate = self.period_gate(multi_period)
        h = h_freq + gate * multi_period  # [B, N, d_model]

        # === 3. Fourier-Aware Cross-Variable Attention ===
        # Modulate with learnable frequency encoding
        freq_enc = self._fourier_encoding(N, x.device)  # [N, d_model]
        h_mod = h + freq_enc.unsqueeze(0)

        attn_out, _ = self.attn(h_mod, h_mod, h_mod)
        h = self.norm1(h + self.dropout_layer(attn_out))
        h = self.norm2(h + self.dropout_layer(self.ffn(h)))

        # === 4. Outputs ===
        features = self.feature_proj(h)  # [B, N, d_model]
        y_freq = self.pred_head(h).permute(0, 2, 1)  # [B, pred_len, N]

        return features, y_freq

    def _fourier_encoding(self, n_vars, device):
        """Learnable Fourier positional encoding for cross-variable attention."""
        pos = torch.arange(n_vars, device=device).float().unsqueeze(1)  # [N, 1]
        omega = self.omega.unsqueeze(0)  # [1, n_freqs]
        angles = pos * omega  # [N, n_freqs]
        enc = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # [N, 2*n_freqs]
        return self.freq_enc_proj(enc)  # [N, d_model]


# ====================== Global Context: Evolving Prototype Bank ======================

class EvolvingPrototypeBank(nn.Module):
    """
    Evolving Prototype Bank for global context modeling.

    Inspired by:
    - DESS (WWW 2026): Evolving proxy generation with momentum updates
    - Medical image segmentation (PANet/ProtoNet): Prototype-based few-shot learning

    Key design:
    - Separate prototype banks for trend and seasonal patterns (multi-level semantics)
    - Cross-attention: input features query relevant prototypes
    - Momentum-based update during training (prototypes evolve with data)
    - Cross-modality residual query for alignment
    """
    def __init__(self, n_prototypes, d_model, n_heads=4, dropout=0.1, momentum=0.01):
        super().__init__()
        self.n_prototypes = n_prototypes
        self.d_model = d_model
        self.momentum = momentum

        # Dual prototype banks: trend patterns and seasonal patterns
        self.trend_protos = nn.Parameter(torch.randn(1, n_prototypes, d_model) * 0.02)
        self.season_protos = nn.Parameter(torch.randn(1, n_prototypes, d_model) * 0.02)

        # Cross-attention: features query prototypes
        self.trend_query = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.season_query = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        # Cross-modality residual fusion
        self.residual_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        self.residual_ffn = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, time_feat, freq_feat):
        """
        Args:
            time_feat: [B, N, d_model] from gradient branch (captures trends/gradients)
            freq_feat: [B, N, d_model] from fourier branch (captures periodicities)
        Returns:
            proto_feat: [B, N, d_model] prototype-enhanced features
        """
        B = time_feat.shape[0]

        # Expand prototypes for batch
        trend_p = self.trend_protos.expand(B, -1, -1)  # [B, K, d]
        season_p = self.season_protos.expand(B, -1, -1)  # [B, K, d]

        # Cross-attention: time features query trend prototypes
        trend_aligned, _ = self.trend_query(time_feat, trend_p, trend_p)  # [B, N, d]

        # Cross-attention: freq features query seasonal prototypes
        season_aligned, _ = self.season_query(freq_feat, season_p, season_p)  # [B, N, d]

        # Cross-modality residual fusion
        proto_combined = trend_aligned + season_aligned  # [B, N, d]
        feat_combined = time_feat + freq_feat  # [B, N, d]

        # Gated residual: control how much prototype info to inject
        gate_input = torch.cat([feat_combined, proto_combined], dim=-1)  # [B, N, 2d]
        gate = self.residual_gate(gate_input)  # [B, N, d]

        residual = self.residual_ffn(gate * proto_combined)
        out = self.norm(feat_combined + residual)  # [B, N, d_model]

        # Evolving update during training
        if self.training:
            self._evolving_update(time_feat, freq_feat)

        return out

    @torch.no_grad()
    def _evolving_update(self, time_feat, freq_feat):
        """
        Momentum-based prototype update (from DESS).
        Prototypes slowly adapt to the data distribution seen during training.
        p = momentum * sigmoid(avg(features))
        """
        # Compute batch-average features as update targets
        time_avg = time_feat.detach().mean(dim=(0, 1), keepdim=True)  # [1, 1, d]
        freq_avg = freq_feat.detach().mean(dim=(0, 1), keepdim=True)  # [1, 1, d]

        # Adaptive momentum
        p_trend = self.momentum * torch.sigmoid(time_avg.mean()).item()
        p_season = self.momentum * torch.sigmoid(freq_avg.mean()).item()

        # Update trend prototypes toward time feature centroids
        self.trend_protos.data = (
            (1 - p_trend) * self.trend_protos.data
            + p_trend * time_avg.expand_as(self.trend_protos)
        )
        # Update seasonal prototypes toward frequency feature centroids
        self.season_protos.data = (
            (1 - p_season) * self.season_protos.data
            + p_season * freq_avg.expand_as(self.season_protos)
        )


# ====================== Fusion: Cross-Modality Residual Fusion ======================

class CrossModalityFusion(nn.Module):
    """
    Cross-Modality Residual Fusion.

    Instead of a simple weighted sum (v1), uses a residual correction structure:
    - DLinear provides the base prediction (reliable, low-variance)
    - Spectral branch provides periodic corrections
    - Prototype features provide global context corrections
    - Cross-attention between time and freq features for mutual enhancement
    """
    def __init__(self, d_model, pred_len, dropout=0.1):
        super().__init__()
        self.d_model = d_model

        # Cross-attention: time attends to freq
        self.cross_attn = nn.MultiheadAttention(d_model, 4, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(d_model)

        # Fusion projection
        self.fuse_proj = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.fuse_norm = nn.LayerNorm(d_model)

        # Correction prediction head
        self.correction_head = nn.Linear(d_model, pred_len)

        # Learnable branch weights (softmax-normalized)
        self.branch_weights = nn.Parameter(torch.tensor([1.0, 0.3, 0.3]))  # base, freq, correction

    def forward(self, time_feat, freq_feat, proto_feat, y_linear, y_freq):
        """
        Args:
            time_feat: [B, N, d_model] from gradient branch
            freq_feat: [B, N, d_model] from fourier branch
            proto_feat: [B, N, d_model] from prototype bank
            y_linear: [B, pred_len, N] DLinear prediction
            y_freq: [B, pred_len, N] frequency branch prediction
        Returns:
            y_hat: [B, pred_len, N] fused prediction
            fused_feat: [B, N, d_model] fused features (for probabilistic head)
        """
        # Cross-attention: time features enhanced by frequency features
        enhanced, _ = self.cross_attn(time_feat, freq_feat, freq_feat)
        enhanced = self.cross_norm(time_feat + enhanced)  # [B, N, d_model]

        # Concatenate all three streams
        combined = torch.cat([enhanced, freq_feat, proto_feat], dim=-1)  # [B, N, 3*d_model]
        fused = self.fuse_proj(combined)  # [B, N, d_model]
        fused = self.fuse_norm(fused + time_feat)  # residual to time branch

        # Generate correction prediction
        y_correction = self.correction_head(fused).permute(0, 2, 1)  # [B, pred_len, N]

        # Learnable branch weight combination
        w = torch.softmax(self.branch_weights, dim=0)
        y_hat = w[0] * y_linear + w[1] * y_freq + w[2] * y_correction

        return y_hat, fused


# ====================== Probabilistic Output Head ======================

class ProbabilisticHead(nn.Module):
    """
    Predicts uncertainty (log-variance) for probabilistic forecasting.

    At training time: provides Gaussian NLL loss for uncertainty estimation.
    At inference time: mu (point prediction) is used for MSE/MAE, sigma for uncertainty.

    The Gaussian NLL: L = 0.5 * (log(sigma^2) + (y - mu)^2 / sigma^2)
    When sigma is constant, this reduces to MSE (safe fallback).
    """
    def __init__(self, d_model, pred_len, n_vars):
        super().__init__()
        self.sigma_proj = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, pred_len),
        )

    def forward(self, fused_feat):
        """
        Args:
            fused_feat: [B, N, d_model]
        Returns:
            log_var: [B, pred_len, N] log-variance of prediction
        """
        log_var = self.sigma_proj(fused_feat).permute(0, 2, 1)  # [B, pred_len, N]
        # Clamp for numerical stability
        log_var = torch.clamp(log_var, min=-10.0, max=5.0)
        return log_var


# ====================== Main Model ======================

class Model(nn.Module):
    """
    TFGNet v6: Gradient-Spectral-Prototype Network

    Three complementary branches with clear roles:
    1. Gradient-Linear Branch: trends, level shifts, low-amplitude dynamics
    2. Fourier-Aware Branch: periodic patterns, seasonal cycles
    3. Evolving Prototype Bank: global context, distribution-level patterns

    Plus probabilistic output for uncertainty quantification.
    """
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in
        self.d_model = configs.d_model
        self.use_prob = getattr(configs, 'use_prob', True)

        # RevIN normalization
        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))

        # Series decomposition
        self.decomposition = SeriesDecomposition(
            kernel_size=getattr(configs, 'moving_avg', 25)
        )

        # Branch 1: DLinear + Temporal Gradient
        self.gradient_branch = GradientLinearBranch(
            seq_len=configs.seq_len,
            pred_len=configs.pred_len,
            n_vars=self.n_vars,
            d_model=configs.d_model,
            dropout=configs.dropout,
        )

        # Branch 2: Fourier-Aware Spectral Processing
        self.fourier_branch = FourierAwareBranch(
            seq_len=configs.seq_len,
            pred_len=configs.pred_len,
            n_vars=self.n_vars,
            d_model=configs.d_model,
            n_heads=configs.n_heads,
            dropout=configs.dropout,
        )

        # Branch 3: Evolving Prototype Bank
        n_prototypes = getattr(configs, 'n_prototypes', 32)
        self.prototype_bank = EvolvingPrototypeBank(
            n_prototypes=n_prototypes,
            d_model=configs.d_model,
            n_heads=min(4, configs.n_heads),
            dropout=configs.dropout,
            momentum=0.01,
        )

        # Cross-Modality Fusion
        self.fusion = CrossModalityFusion(
            d_model=configs.d_model,
            pred_len=configs.pred_len,
            dropout=configs.dropout,
        )

        # Probabilistic Head
        if self.use_prob:
            self.prob_head = ProbabilisticHead(
                d_model=configs.d_model,
                pred_len=configs.pred_len,
                n_vars=self.n_vars,
            )

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        """
        Args:
            x_enc: [B, seq_len, N] input time series
        Returns:
            y_hat: [B, pred_len, N] point prediction
            log_var: [B, pred_len, N] log-variance (for probabilistic loss)
            dummy: scalar 0.0 (compatibility with training loop)
        """
        # 1. RevIN normalization
        x_norm = self.revin(x_enc, 'norm')

        # 2. Series decomposition
        seasonal, trend = self.decomposition(x_norm)

        # 3. Gradient-Linear Branch (processes trend + seasonal, outputs DLinear prediction)
        grad_feat, y_linear = self.gradient_branch(seasonal, trend)
        # grad_feat: [B, N, d_model], y_linear: [B, pred_len, N]

        # 4. Fourier-Aware Branch (processes seasonal component)
        freq_feat, y_freq = self.fourier_branch(seasonal)
        # freq_feat: [B, N, d_model], y_freq: [B, pred_len, N]

        # 5. Evolving Prototype Bank (fuses gradient and frequency features)
        proto_feat = self.prototype_bank(grad_feat, freq_feat)
        # proto_feat: [B, N, d_model]

        # 6. Cross-Modality Fusion
        y_hat, fused_feat = self.fusion(
            grad_feat, freq_feat, proto_feat, y_linear, y_freq
        )
        # y_hat: [B, pred_len, N], fused_feat: [B, N, d_model]

        # 7. RevIN denormalization
        y_hat = self.revin(y_hat, 'denorm')

        # 8. Probabilistic output
        if self.use_prob:
            log_var = self.prob_head(fused_feat)  # [B, pred_len, N]
        else:
            log_var = torch.zeros_like(y_hat)

        return y_hat, log_var, torch.tensor(0.0, device=x_enc.device)
