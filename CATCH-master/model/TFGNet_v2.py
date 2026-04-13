"""
TFGNet v2: Time-Frequency Network with Gated Fusion

Simplified from TFGNet v1 based on ablation study findings:
- Removed Global Feature Library (ablation showed it hurts performance)
- Simplified fusion module (2 inputs instead of 3)
- Kept: series decomposition, ReIm frequency branch, gated cross-domain fusion

Key results from ablation on ETTm1:
  Full TFGNet:      0.3266
  NoGlobal:         0.3247 (better!)  -> removing global library improves results
  NoDecomp:         0.3357 (worse)    -> decomposition is critical
  NoFreq:           0.3322 (worse)    -> frequency branch is important
  NoFusion:         0.3292 (worse)    -> gated fusion helps
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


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
        elif mode == 'transform':
            x = (x - self.mean) / self.stdev
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
        return x


class SeriesDecomposition(nn.Module):
    """Moving average based series decomposition."""
    def __init__(self, kernel_size=25):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=padding)

    def forward(self, x):
        # x: [B, T, N]
        trend = self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)
        seasonal = x - trend
        return seasonal, trend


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
        attn_out, _ = self.self_attn(x, x, x)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x


# ====================== Time Branch ======================

class TimeBranchEncoder(nn.Module):
    """iTransformer-style: each variable is a token."""
    def __init__(self, seq_len, d_model, n_heads, e_layers, d_ff, dropout=0.1):
        super().__init__()
        self.var_embedding = nn.Linear(seq_len, d_model)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(e_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # x: [B, T, N] -> [B, N, T] -> [B, N, d_model]
        x = x.permute(0, 2, 1)
        x = self.dropout(self.var_embedding(x))
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)  # [B, N, d_model]


# ====================== Frequency Branch ======================

class FrequencyBranch(nn.Module):
    """FFT -> ReIm processing -> cross-channel attention -> iFFT."""
    def __init__(self, seq_len, pred_len, n_vars, d_model, n_heads, e_layers, d_ff, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len

        # Separate real and imaginary projections (ReIm Block)
        self.real_proj = nn.Sequential(nn.Linear(seq_len, d_model), nn.GELU(), nn.Dropout(dropout))
        self.imag_proj = nn.Sequential(nn.Linear(seq_len, d_model), nn.GELU(), nn.Dropout(dropout))

        # Cross-channel transformer in frequency domain
        self.freq_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(e_layers)
        ])
        self.freq_norm = nn.LayerNorm(d_model)

        # Prediction heads
        self.real_head = nn.Linear(d_model, pred_len)
        self.imag_head = nn.Linear(d_model, pred_len)
        self.feature_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, T, N = x.shape
        x_t = x.permute(0, 2, 1).float()
        x_freq = torch.fft.fft(x_t, dim=-1)

        h_real = self.real_proj(x_freq.real)
        h_imag = self.imag_proj(x_freq.imag)
        h = h_real + h_imag

        for layer in self.freq_layers:
            h = layer(h)
        h = self.freq_norm(h)

        freq_features = self.feature_proj(h)

        pred_real = self.real_head(h)
        pred_imag = self.imag_head(h)
        pred_complex = torch.complex(pred_real.float(), pred_imag.float())

        pred_time = torch.fft.ifft(pred_complex).real.to(h.dtype)
        pred_time = pred_time.permute(0, 2, 1)

        return freq_features, pred_time, pred_complex.permute(0, 2, 1)


# ====================== Gated Cross-Domain Fusion ======================

class GatedFusion(nn.Module):
    """Simplified gated fusion for two inputs (time + freq)."""
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        # Bidirectional cross-attention
        self.time_cross_attn = nn.MultiheadAttention(d_model, 4, dropout=dropout, batch_first=True)
        self.freq_cross_attn = nn.MultiheadAttention(d_model, 4, dropout=dropout, batch_first=True)

        # Gate
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, time_feat, freq_feat):
        # Cross-attention
        time_enhanced, _ = self.time_cross_attn(time_feat, freq_feat, freq_feat)
        freq_enhanced, _ = self.freq_cross_attn(freq_feat, time_feat, time_feat)

        # Gated combination
        gate_input = torch.cat([time_enhanced, freq_enhanced], dim=-1)
        g = self.gate(gate_input)
        fused = g * time_enhanced + (1 - g) * freq_enhanced

        return self.norm(fused)


# ====================== Main Model ======================

class Model(nn.Module):
    """
    TFGNet v2: Time-Frequency Network with Gated Fusion

    Simplified architecture (no global library):
    1. Series decomposition (trend + seasonal)
    2. Time branch: iTransformer on seasonal
    3. Frequency branch: ReIm FFT processing on full input
    4. Gated cross-domain fusion
    5. Learnable branch weights for final prediction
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

        # Gated fusion
        self.fusion = GatedFusion(configs.d_model, configs.dropout)

        # Output
        self.output_proj = nn.Linear(configs.d_model, configs.pred_len)
        self.branch_weights = nn.Parameter(torch.tensor([1.0, 1.0, 0.1]))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        # 1. Normalize
        x_norm = self.revin(x_enc, 'norm')

        # 2. Decompose
        seasonal, trend = self.decomposition(x_norm)

        # 3. Time branch on seasonal
        time_features = self.time_branch(seasonal)  # [B, N, d_model]

        # 4. Trend prediction
        trend_pred = self.trend_proj(trend.permute(0, 2, 1)).permute(0, 2, 1)

        # 5. Frequency branch on full input
        freq_features, freq_pred, pred_complex = self.freq_branch(x_norm)

        # 6. Gated fusion
        fused = self.fusion(time_features, freq_features)  # [B, N, d_model]

        # 7. Output
        seasonal_pred = self.output_proj(fused).permute(0, 2, 1)

        # 8. Weighted combination
        w = torch.softmax(self.branch_weights, dim=0)
        prediction = w[0] * seasonal_pred + w[1] * trend_pred + w[2] * freq_pred

        # 9. Denormalize
        prediction = self.revin(prediction, 'denorm')

        return prediction, pred_complex, torch.tensor(0.0, device=x_enc.device)
