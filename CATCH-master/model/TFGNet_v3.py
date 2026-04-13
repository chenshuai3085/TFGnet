"""
TFGNet v3: Time-Frequency-Global Network with Instance-Adaptive Branch Weighting

Key improvement over v1:
- Instance-Adaptive Branch Weighting (IABW): dynamically adjusts time/freq/global
  branch contributions based on each input instance's frequency characteristics.
- Extracts lightweight input descriptors (spectral energy ratio, temporal variance)
  and uses them to condition branch weights per-instance, per-variable.
- This allows the model to automatically suppress the frequency branch for
  non-stationary, low-frequency-dominated inputs (like ETTh2).

Architecture:
  1. Time Branch: iTransformer with series decomposition (same as v1)
  2. Frequency Branch: ReIm FFT processing (same as v1)
  3. Global Feature Library: Learnable prototypes (same as v1)
  4. Gated Cross-Domain Fusion: 3-input gating (same as v1)
  5. NEW: Instance-Adaptive Branch Weighting (replaces static branch_weights)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# Reuse building blocks from TFGNet v1
from model.TFGNet import (
    RevIN, SeriesDecomposition, TimeBranchEncoder,
    FrequencyBranch, GlobalFeatureLibrary, GatedCrossDomainFusion,
    TransformerEncoderLayer
)


class InstanceAdaptiveBranchWeighting(nn.Module):
    """
    Instance-Adaptive Branch Weighting (IABW).

    Computes per-instance, per-variable branch weights based on
    lightweight spectral and temporal descriptors of the input.

    Input descriptors (per variable):
    1. Spectral energy ratio: low_freq_energy / total_energy
    2. Temporal variance: normalized variance of the input
    3. Autocorrelation at lag 1: measure of temporal smoothness
    4. Trend strength: variance of trend / variance of original

    These 4 features are used to predict 3 branch weights via a small MLP.
    """
    def __init__(self, seq_len, n_descriptors=4, n_branches=3, hidden_dim=32):
        super().__init__()
        self.seq_len = seq_len
        self.n_branches = n_branches

        # Cutoff frequency index for low/high split
        # Low frequency: periods > seq_len (< 1/seq_len cycles)
        # Using 1/4 of total frequency bins as "low"
        self.low_freq_cutoff = max(1, seq_len // 4)

        # MLP: descriptors -> branch weights
        self.weight_net = nn.Sequential(
            nn.Linear(n_descriptors, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_branches),
        )

        # Learnable base weights (bias term)
        self.base_weights = nn.Parameter(torch.tensor([1.0, 1.0, 0.1]))

    def _compute_descriptors(self, x):
        """
        Compute lightweight descriptors for each variable in the batch.
        x: [B, T, N] (normalized input)
        Returns: [B, N, n_descriptors]
        """
        B, T, N = x.shape
        x_var = x.permute(0, 2, 1)  # [B, N, T]

        # 1. Spectral energy ratio (low / total)
        x_fft = torch.fft.rfft(x_var.float(), dim=-1)  # [B, N, T//2+1]
        magnitudes_sq = x_fft.real ** 2 + x_fft.imag ** 2  # [B, N, T//2+1]
        total_energy = magnitudes_sq.sum(dim=-1, keepdim=True) + 1e-8
        low_energy = magnitudes_sq[:, :, :self.low_freq_cutoff].sum(dim=-1, keepdim=True)
        spectral_ratio = (low_energy / total_energy).to(x.dtype)  # [B, N, 1]

        # 2. Normalized temporal variance
        var = x_var.var(dim=-1, keepdim=True)  # [B, N, 1]
        # Normalize across variables for each batch
        var_norm = var / (var.mean(dim=1, keepdim=True) + 1e-8)

        # 3. Autocorrelation at lag 1
        x_centered = x_var - x_var.mean(dim=-1, keepdim=True)
        ac_num = (x_centered[:, :, 1:] * x_centered[:, :, :-1]).mean(dim=-1, keepdim=True)
        ac_den = x_centered.var(dim=-1, keepdim=True) + 1e-8
        autocorr = (ac_num / ac_den).clamp(-1, 1)  # [B, N, 1]

        # 4. Trend strength: how much of the variance is in the trend
        # Simple proxy: variance of cumsum-based trend / total variance
        # Use a simple moving average as trend proxy
        kernel_size = min(25, T)
        padding = (kernel_size - 1) // 2
        avg_pool = F.avg_pool1d(x_var, kernel_size=kernel_size, stride=1, padding=padding)
        trend_var = avg_pool.var(dim=-1, keepdim=True)
        trend_strength = trend_var / (var + 1e-8)
        trend_strength = trend_strength.clamp(0, 1)  # [B, N, 1]

        # Concatenate descriptors
        descriptors = torch.cat([spectral_ratio, var_norm, autocorr, trend_strength], dim=-1)  # [B, N, 4]
        return descriptors

    def forward(self, x):
        """
        x: [B, T, N] (normalized input)
        Returns: [B, N, n_branches] softmax-normalized branch weights
        """
        descriptors = self._compute_descriptors(x)  # [B, N, 4]

        # Average descriptors across variables for instance-level stability
        # Then broadcast back to per-variable
        instance_desc = descriptors.mean(dim=1, keepdim=True)  # [B, 1, 4]

        # MLP on instance-level descriptors
        weight_logits = self.weight_net(instance_desc)  # [B, 1, 3]

        # Add base weights and apply softmax
        weights = torch.softmax(weight_logits + self.base_weights, dim=-1)  # [B, 1, 3]

        # Broadcast to all variables
        weights = weights.expand(-1, descriptors.shape[1], -1)  # [B, N, 3]

        return weights


class Model(nn.Module):
    """
    TFGNet v3: Time-Frequency-Global Network with Instance-Adaptive Branch Weighting

    Same architecture as v1, but replaces static branch_weights with IABW:
    1. Series decomposition (trend + seasonal)
    2. Time branch: iTransformer on seasonal
    3. Frequency branch: ReIm FFT processing on full input
    4. Global feature library: prototype cross-attention
    5. Gated cross-domain fusion
    6. NEW: Instance-adaptive branch weights (conditioned on input spectral/temporal stats)
    """
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in
        self.d_model = configs.d_model

        # RevIN
        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))

        # Decomposition
        self.decomposition = SeriesDecomposition(kernel_size=getattr(configs, 'moving_avg', 25))

        # Time branch
        self.time_branch = TimeBranchEncoder(
            configs.seq_len, configs.d_model, configs.n_heads,
            configs.e_layers, configs.d_ff, configs.dropout
        )

        # Trend predictor
        self.trend_proj = nn.Linear(configs.seq_len, configs.pred_len)

        # Frequency branch
        self.freq_branch = FrequencyBranch(
            configs.seq_len, configs.pred_len, self.n_vars,
            configs.d_model, configs.n_heads,
            max(1, configs.e_layers - 1), configs.d_ff, configs.dropout
        )

        # Global feature library
        n_prototypes = getattr(configs, 'n_prototypes', 32)
        self.global_library = GlobalFeatureLibrary(
            n_prototypes=n_prototypes,
            d_model=configs.d_model,
            n_heads=min(4, configs.n_heads),
            dropout=configs.dropout
        )

        # Gated fusion
        self.fusion = GatedCrossDomainFusion(
            d_model=configs.d_model,
            dropout=configs.dropout
        )

        # Output
        self.output_proj = nn.Linear(configs.d_model, configs.pred_len)

        # Instance-Adaptive Branch Weighting (replaces static branch_weights)
        self.iabw = InstanceAdaptiveBranchWeighting(
            seq_len=configs.seq_len,
            n_descriptors=4,
            n_branches=3,
            hidden_dim=32
        )

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        # 1. Normalize
        x_norm = self.revin(x_enc, 'norm')

        # 2. Compute instance-adaptive branch weights (before decomposition)
        branch_weights = self.iabw(x_norm)  # [B, N, 3]

        # 3. Decompose
        seasonal, trend = self.decomposition(x_norm)

        # 4. Time branch on seasonal
        time_features = self.time_branch(seasonal)  # [B, N, d_model]

        # 5. Trend prediction
        trend_pred = self.trend_proj(trend.permute(0, 2, 1)).permute(0, 2, 1)  # [B, pred_len, N]

        # 6. Frequency branch on full input
        freq_features, freq_pred, pred_complex = self.freq_branch(x_norm)

        # 7. Global feature library
        global_features = self.global_library(time_features)

        # 8. Gated fusion
        fused = self.fusion(time_features, freq_features, global_features)  # [B, N, d_model]

        # 9. Output
        seasonal_pred = self.output_proj(fused).permute(0, 2, 1)  # [B, pred_len, N]

        # 10. Instance-adaptive weighted combination
        # branch_weights: [B, N, 3] -> need [B, 1, N] for each branch
        w_seasonal = branch_weights[:, :, 0].unsqueeze(1)   # [B, 1, N]
        w_trend = branch_weights[:, :, 1].unsqueeze(1)      # [B, 1, N]
        w_freq = branch_weights[:, :, 2].unsqueeze(1)       # [B, 1, N]

        prediction = w_seasonal * seasonal_pred + w_trend * trend_pred + w_freq * freq_pred

        # 11. Denormalize
        prediction = self.revin(prediction, 'denorm')

        return prediction, pred_complex, torch.tensor(0.0, device=x_enc.device)
