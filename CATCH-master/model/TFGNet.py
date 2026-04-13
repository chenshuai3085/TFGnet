"""
TFGNet: Time-Frequency-Global Network for Multivariate Time Series Forecasting

Architecture:
  1. Time Branch: iTransformer with series decomposition (trend + seasonal)
  2. Frequency Branch: FFT -> ReIm separate processing -> channel-aware attention -> iFFT
  3. Global Feature Library: Learnable prototype embeddings for global pattern matching
  4. Gated Cross-Domain Fusion: Learnable gating mechanism to fuse time/freq/global features
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from einops import rearrange


# ====================== Building Blocks ======================

class RevIN(nn.Module):
    """Reversible Instance Normalization - single instance at model top level."""
    def __init__(self, num_features, eps=1e-5, affine=False):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x, mode):
        # x: [B, T, N]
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
        elif mode == 'transform':
            # Apply stored stats without recomputing (for freq loss on targets)
            x = (x - self.mean) / self.stdev
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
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


# ====================== Time Branch ======================

class TimeBranchEncoder(nn.Module):
    """
    iTransformer-style encoder: each variable is a token.
    Input [B, T, N] -> transpose -> embed each variable's time series -> self-attention across variables.
    """
    def __init__(self, seq_len, d_model, n_heads, e_layers, d_ff, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.d_model = d_model
        # Variable embedding: project T-dim time series into d_model
        self.var_embedding = nn.Linear(seq_len, d_model)
        self.dropout = nn.Dropout(dropout)
        # Transformer encoder layers
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(e_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # x: [B, T, N] -> [B, N, T]
        x = x.permute(0, 2, 1)
        # Embed: [B, N, T] -> [B, N, d_model]
        x = self.dropout(self.var_embedding(x))
        # Self-attention across variables
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return x  # [B, N, d_model]


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # Self-attention
        attn_out, _ = self.self_attn(x, x, x)
        x = self.norm1(x + attn_out)
        # FFN
        x = self.norm2(x + self.ffn(x))
        return x


# ====================== Frequency Branch ======================

class FrequencyBranch(nn.Module):
    """
    FFT -> separate real/imag processing (ReIm-style) -> channel-aware attention -> inverse FFT.
    Inspired by FreDN and CATCH.
    Uses full FFT (not rfft) for compatibility with frequency_loss.
    """
    def __init__(self, seq_len, pred_len, n_vars, d_model, n_heads, e_layers, d_ff, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_vars = n_vars

        # Full FFT length = seq_len
        self.freq_len = seq_len

        # Separate real and imaginary projections (ReIm Block concept from FreDN)
        self.real_proj = nn.Sequential(
            nn.Linear(self.freq_len, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.imag_proj = nn.Sequential(
            nn.Linear(self.freq_len, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Cross-channel transformer in frequency domain
        self.freq_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(e_layers)
        ])
        self.freq_norm = nn.LayerNorm(d_model)

        # Project back to prediction length frequency representation (full FFT)
        self.real_head = nn.Linear(d_model, pred_len)
        self.imag_head = nn.Linear(d_model, pred_len)

        # Feature output projection (for fusion)
        self.feature_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        # x: [B, T, N] (already normalized)
        B, T, N = x.shape

        # 1. FFT per variable: [B, T, N] -> permute -> [B, N, T] -> fft -> [B, N, T] (complex)
        # Force float32 for cuFFT compatibility with AMP
        x_t = x.permute(0, 2, 1).float()
        x_freq = torch.fft.fft(x_t, dim=-1)  # [B, N, seq_len] complex

        # 2. Separate real and imaginary parts
        x_real = x_freq.real  # [B, N, seq_len]
        x_imag = x_freq.imag  # [B, N, seq_len]

        # 3. Project real and imag separately, then combine (ReIm Block)
        h_real = self.real_proj(x_real)  # [B, N, d_model]
        h_imag = self.imag_proj(x_imag)  # [B, N, d_model]
        h = h_real + h_imag  # Additive combination

        # 4. Cross-channel attention in frequency domain
        for layer in self.freq_layers:
            h = layer(h)
        h = self.freq_norm(h)  # [B, N, d_model]

        # 5. Feature output for fusion
        freq_features = self.feature_proj(h)  # [B, N, d_model]

        # 6. Reconstruct frequency for prediction (full complex spectrum)
        pred_real = self.real_head(h)  # [B, N, pred_len]
        pred_imag = self.imag_head(h)  # [B, N, pred_len]
        pred_complex = torch.complex(pred_real.float(), pred_imag.float())  # [B, N, pred_len]

        # 7. Inverse FFT to get time-domain prediction (force float32 for cuFFT compatibility)
        pred_time = torch.fft.ifft(pred_complex).real.to(h.dtype)  # [B, N, pred_len]
        pred_time = pred_time.permute(0, 2, 1)  # [B, pred_len, N]

        # pred_complex permuted to [B, pred_len, N] for freq loss compatibility
        return freq_features, pred_time, pred_complex.permute(0, 2, 1)


# ====================== Global Feature Library ======================

class GlobalFeatureLibrary(nn.Module):
    """
    Learnable global prototype embeddings that capture recurring temporal patterns.
    Inspired by GTR (global temporal retrieval) and PFRP (prototype memory bank).

    The library stores K learnable prototypes. For each input, we compute attention
    between the input features and the prototypes, then aggregate global patterns
    to augment the representations.
    """
    def __init__(self, n_prototypes, d_model, n_heads=4, dropout=0.1):
        super().__init__()
        self.n_prototypes = n_prototypes
        self.d_model = d_model

        # Learnable prototype embeddings
        self.prototypes = nn.Parameter(torch.randn(1, n_prototypes, d_model) * 0.02)

        # Cross-attention: input queries the prototypes
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # Gate to control how much global info to inject
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: [B, N, d_model] - per-variable features
        B = x.shape[0]

        # Expand prototypes for batch
        prototypes = self.prototypes.expand(B, -1, -1)  # [B, K, d_model]

        # Cross-attention: x queries prototypes
        global_info, _ = self.cross_attn(x, prototypes, prototypes)  # [B, N, d_model]
        global_info = self.dropout(global_info)

        # Gated fusion of local features and global patterns
        gate_input = torch.cat([x, global_info], dim=-1)  # [B, N, 2*d_model]
        gate = self.gate(gate_input)  # [B, N, d_model], values in [0, 1]

        out = x + gate * global_info
        out = self.norm(out)

        return out  # [B, N, d_model]


# ====================== Gated Cross-Domain Fusion ======================

class GatedCrossDomainFusion(nn.Module):
    """
    Learnable gated fusion of time-domain and frequency-domain features.
    Replaces the parameterless PFA Hadamard product with a learned mechanism.

    Inspired by DTAF's dual-branch attention and GFMixer's gradient aggregation.
    """
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.d_model = d_model

        # Cross-attention: time queries freq, freq queries time
        self.time_to_freq_attn = nn.MultiheadAttention(d_model, 4, dropout=dropout, batch_first=True)
        self.freq_to_time_attn = nn.MultiheadAttention(d_model, 4, dropout=dropout, batch_first=True)

        # Gating mechanism
        self.fusion_gate = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.Sigmoid()
        )

        # Final projection
        self.proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, time_feat, freq_feat, global_feat):
        # time_feat: [B, N, d_model]
        # freq_feat: [B, N, d_model]
        # global_feat: [B, N, d_model]

        # Cross-domain attention
        time_enhanced, _ = self.time_to_freq_attn(time_feat, freq_feat, freq_feat)  # [B, N, d_model]
        freq_enhanced, _ = self.freq_to_time_attn(freq_feat, time_feat, time_feat)  # [B, N, d_model]

        # Gated fusion
        gate_input = torch.cat([time_enhanced, freq_enhanced, global_feat], dim=-1)  # [B, N, 3*d_model]
        gate = self.fusion_gate(gate_input)  # [B, N, d_model]

        # Weighted combination
        fused = gate * time_enhanced + (1 - gate) * freq_enhanced

        # Combine with global features
        combined = torch.cat([fused, global_feat], dim=-1)  # [B, N, 2*d_model]
        output = self.proj(combined)  # [B, N, d_model]
        output = self.norm(output)

        return output  # [B, N, d_model]


# ====================== Main Model ======================

class Model(nn.Module):
    """
    TFGNet: Time-Frequency-Global Network

    Combines three complementary branches:
    1. Time branch processes temporal patterns via inverted transformer
    2. Frequency branch captures spectral features via ReIm processing
    3. Global feature library provides recurring pattern prototypes
    4. Gated fusion adaptively combines all three
    """
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in
        self.d_model = configs.d_model

        # Single RevIN at top level (fixes double normalization bug)
        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))

        # Series decomposition
        self.decomposition = SeriesDecomposition(kernel_size=getattr(configs, 'moving_avg', 25))

        # Time branch (processes seasonal component via iTransformer-style)
        self.time_branch = TimeBranchEncoder(
            seq_len=configs.seq_len,
            d_model=configs.d_model,
            n_heads=configs.n_heads,
            e_layers=configs.e_layers,
            d_ff=configs.d_ff,
            dropout=configs.dropout
        )

        # Trend predictor (simple linear for trend component)
        self.trend_proj = nn.Linear(configs.seq_len, configs.pred_len)

        # Frequency branch
        self.freq_branch = FrequencyBranch(
            seq_len=configs.seq_len,
            pred_len=configs.pred_len,
            n_vars=self.n_vars,
            d_model=configs.d_model,
            n_heads=configs.n_heads,
            e_layers=max(1, configs.e_layers - 1),  # Slightly fewer layers for freq
            d_ff=configs.d_ff,
            dropout=configs.dropout
        )

        # Global feature library
        n_prototypes = getattr(configs, 'n_prototypes', 32)
        self.global_library = GlobalFeatureLibrary(
            n_prototypes=n_prototypes,
            d_model=configs.d_model,
            n_heads=min(4, configs.n_heads),
            dropout=configs.dropout
        )

        # Gated cross-domain fusion
        self.fusion = GatedCrossDomainFusion(
            d_model=configs.d_model,
            dropout=configs.dropout
        )

        # Output projection: d_model -> pred_len
        self.output_proj = nn.Linear(configs.d_model, configs.pred_len)

        # Learnable weights for combining predictions from different branches
        self.branch_weights = nn.Parameter(torch.tensor([1.0, 1.0, 0.1]))  # [seasonal, trend, freq]

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        # x_enc: [B, seq_len, N]

        # 1. RevIN normalization
        x_norm = self.revin(x_enc, 'norm')

        # 2. Series decomposition
        seasonal, trend = self.decomposition(x_norm)

        # 3. Time branch (on seasonal component)
        time_features = self.time_branch(seasonal)  # [B, N, d_model]

        # 4. Trend prediction (simple linear projection)
        trend_pred = self.trend_proj(trend.permute(0, 2, 1)).permute(0, 2, 1)  # [B, pred_len, N]

        # 5. Frequency branch (on full normalized input)
        freq_features, freq_pred, pred_complex = self.freq_branch(x_norm)  # [B, N, d_model], [B, pred_len, N]

        # 6. Global feature library (enhance time features with global patterns)
        global_features = self.global_library(time_features)  # [B, N, d_model]

        # 7. Gated cross-domain fusion
        fused = self.fusion(time_features, freq_features, global_features)  # [B, N, d_model]

        # 8. Output projection: [B, N, d_model] -> [B, N, pred_len] -> [B, pred_len, N]
        seasonal_pred = self.output_proj(fused).permute(0, 2, 1)  # [B, pred_len, N]

        # 9. Combine seasonal prediction with trend prediction and frequency auxiliary
        w = torch.softmax(self.branch_weights, dim=0)
        prediction = w[0] * seasonal_pred + w[1] * trend_pred + w[2] * freq_pred

        # 10. RevIN denormalization
        prediction = self.revin(prediction, 'denorm')

        # Return: prediction, freq complex [B, pred_len, N] (for freq loss), dummy dcloss
        return prediction, pred_complex, torch.tensor(0.0, device=x_enc.device)
