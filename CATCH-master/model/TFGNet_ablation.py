"""
TFGNet Ablation Variants

Creates model variants that disable individual components for ablation study.
"""

import torch
import torch.nn as nn
from model.TFGNet import (
    Model as TFGNetModel,
    RevIN, SeriesDecomposition, TimeBranchEncoder,
    FrequencyBranch, GlobalFeatureLibrary, GatedCrossDomainFusion,
    TransformerEncoderLayer
)


class Model_NoGlobal(TFGNetModel):
    """TFGNet without Global Feature Library (ablation)."""
    def __init__(self, configs):
        super().__init__(configs)
        # Replace global library with identity
        self.global_library = None

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        x_norm = self.revin(x_enc, 'norm')
        seasonal, trend = self.decomposition(x_norm)
        time_features = self.time_branch(seasonal)
        trend_pred = self.trend_proj(trend.permute(0, 2, 1)).permute(0, 2, 1)
        freq_features, freq_pred, pred_complex = self.freq_branch(x_norm)
        # Skip global library, use time_features directly as "global"
        fused = self.fusion(time_features, freq_features, time_features)
        seasonal_pred = self.output_proj(fused).permute(0, 2, 1)
        w = torch.softmax(self.branch_weights, dim=0)
        prediction = w[0] * seasonal_pred + w[1] * trend_pred + w[2] * freq_pred
        prediction = self.revin(prediction, 'denorm')
        return prediction, pred_complex, torch.tensor(0.0, device=x_enc.device)


class Model_NoFreq(TFGNetModel):
    """TFGNet without Frequency Branch (ablation)."""
    def __init__(self, configs):
        super().__init__(configs)
        self.freq_branch = None

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        x_norm = self.revin(x_enc, 'norm')
        seasonal, trend = self.decomposition(x_norm)
        time_features = self.time_branch(seasonal)
        trend_pred = self.trend_proj(trend.permute(0, 2, 1)).permute(0, 2, 1)
        global_features = self.global_library(time_features)
        # Simple fusion without freq: just combine time and global
        fused = global_features  # Use globally-enhanced features directly
        seasonal_pred = self.output_proj(fused).permute(0, 2, 1)
        prediction = seasonal_pred + trend_pred
        prediction = self.revin(prediction, 'denorm')
        # Return dummy complex_z for compatibility
        B, T, N = x_enc.shape
        dummy_complex = torch.zeros(B, self.pred_len, N, dtype=torch.cfloat, device=x_enc.device)
        return prediction, dummy_complex, torch.tensor(0.0, device=x_enc.device)


class Model_NoDecomp(TFGNetModel):
    """TFGNet without Series Decomposition (ablation)."""
    def __init__(self, configs):
        super().__init__(configs)
        self.decomposition = None
        self.trend_proj = None

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        x_norm = self.revin(x_enc, 'norm')
        # No decomposition: feed full input to time branch
        time_features = self.time_branch(x_norm)
        freq_features, freq_pred, pred_complex = self.freq_branch(x_norm)
        global_features = self.global_library(time_features)
        fused = self.fusion(time_features, freq_features, global_features)
        seasonal_pred = self.output_proj(fused).permute(0, 2, 1)
        w = torch.softmax(self.branch_weights[:2], dim=0)  # Only 2 branches
        prediction = w[0] * seasonal_pred + w[1] * freq_pred
        prediction = self.revin(prediction, 'denorm')
        return prediction, pred_complex, torch.tensor(0.0, device=x_enc.device)


class Model_NoFusion(TFGNetModel):
    """TFGNet without Gated Cross-Domain Fusion (simple concatenation instead)."""
    def __init__(self, configs):
        super().__init__(configs)
        self.fusion = None
        # Simple concat + project instead of gated fusion
        self.simple_fusion = nn.Sequential(
            nn.Linear(configs.d_model * 3, configs.d_model),
            nn.GELU(),
            nn.LayerNorm(configs.d_model),
        )

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        x_norm = self.revin(x_enc, 'norm')
        seasonal, trend = self.decomposition(x_norm)
        time_features = self.time_branch(seasonal)
        trend_pred = self.trend_proj(trend.permute(0, 2, 1)).permute(0, 2, 1)
        freq_features, freq_pred, pred_complex = self.freq_branch(x_norm)
        global_features = self.global_library(time_features)
        # Simple concatenation fusion
        fused = self.simple_fusion(torch.cat([time_features, freq_features, global_features], dim=-1))
        seasonal_pred = self.output_proj(fused).permute(0, 2, 1)
        w = torch.softmax(self.branch_weights, dim=0)
        prediction = w[0] * seasonal_pred + w[1] * trend_pred + w[2] * freq_pred
        prediction = self.revin(prediction, 'denorm')
        return prediction, pred_complex, torch.tensor(0.0, device=x_enc.device)
