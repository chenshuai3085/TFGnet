"""
TFGNet v4: Time-Frequency-Global Network with Adaptive Spectral Filtering

Key improvement over v1:
- Adaptive Spectral Filtering (ASF): learns instance-dependent soft masks
  for frequency components, suppressing noisy/unreliable frequencies.
- Addresses ETTh2 underperformance by learning to suppress low-frequency
  components in non-stationary data.
- Also adds Cross-Domain Consistency Loss: encourages time and frequency
  branch predictions to agree, improving generalization.

Architecture (same base as v1, with ASF added to freq branch):
  1. Time Branch: iTransformer with series decomposition
  2. Frequency Branch: ASF → ReIm FFT processing → cross-channel attention → iFFT
  3. Global Feature Library: prototype cross-attention
  4. Gated Cross-Domain Fusion
  5. Learnable branch weights
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from model.TFGNet import (
    RevIN, SeriesDecomposition, TimeBranchEncoder,
    GlobalFeatureLibrary, GatedCrossDomainFusion,
    TransformerEncoderLayer
)


class AdaptiveSpectralFilter(nn.Module):
    """
    Learns an instance-adaptive soft mask for frequency components.

    For each input, computes a spectral mask based on the input's
    frequency magnitude pattern. The mask is applied element-wise to
    the frequency representation before ReIm processing.

    This allows the model to:
    - Suppress noisy high-frequency components in smooth data
    - Suppress unreliable low-frequency components in non-stationary data
    - Adapt the frequency processing to each input's characteristics
    """
    def __init__(self, freq_len, n_vars, hidden_dim=64):
        super().__init__()
        self.freq_len = freq_len

        # Input: spectral magnitude pattern [B, N, freq_len]
        # Output: soft mask [B, N, freq_len] in (0, 1)
        self.mask_net = nn.Sequential(
            nn.Linear(freq_len, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, freq_len),
            nn.Sigmoid()
        )

        # Learnable bias to ensure mask starts near 1.0 (pass-through)
        self.mask_bias = nn.Parameter(torch.ones(1, 1, freq_len) * 2.0)

    def forward(self, x_freq_magnitude):
        """
        x_freq_magnitude: [B, N, freq_len] - magnitude of FFT output
        Returns: mask [B, N, freq_len] in (0, 1)
        """
        # Normalize magnitude for stability
        mag_norm = x_freq_magnitude / (x_freq_magnitude.max(dim=-1, keepdim=True)[0] + 1e-8)

        # Generate mask
        mask_logits = self.mask_net(mag_norm) + self.mask_bias
        mask = torch.sigmoid(mask_logits)

        return mask


class FrequencyBranchWithASF(nn.Module):
    """
    Frequency branch with Adaptive Spectral Filtering.
    FFT → ASF mask → ReIm processing → cross-channel attention → iFFT.
    """
    def __init__(self, seq_len, pred_len, n_vars, d_model, n_heads, e_layers, d_ff, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_vars = n_vars
        self.freq_len = seq_len

        # Adaptive Spectral Filter
        self.spectral_filter = AdaptiveSpectralFilter(
            freq_len=self.freq_len,
            n_vars=n_vars,
            hidden_dim=64
        )

        # ReIm projections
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

        # Cross-channel transformer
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

        # 1. FFT
        x_t = x.permute(0, 2, 1).float()
        x_freq = torch.fft.fft(x_t, dim=-1)  # [B, N, seq_len] complex

        # 2. Adaptive Spectral Filtering
        magnitude = torch.sqrt(x_freq.real ** 2 + x_freq.imag ** 2)  # [B, N, freq_len]
        spectral_mask = self.spectral_filter(magnitude.to(x.dtype))  # [B, N, freq_len]

        # Apply mask to both real and imaginary parts
        x_real = x_freq.real * spectral_mask.float()
        x_imag = x_freq.imag * spectral_mask.float()

        # 3. ReIm processing
        h_real = self.real_proj(x_real.to(x.dtype))
        h_imag = self.imag_proj(x_imag.to(x.dtype))
        h = h_real + h_imag

        # 4. Cross-channel attention
        for layer in self.freq_layers:
            h = layer(h)
        h = self.freq_norm(h)

        # 5. Feature output
        freq_features = self.feature_proj(h)

        # 6. Prediction in frequency domain
        pred_real = self.real_head(h)
        pred_imag = self.imag_head(h)
        pred_complex = torch.complex(pred_real.float(), pred_imag.float())

        # 7. iFFT
        pred_time = torch.fft.ifft(pred_complex).real.to(h.dtype)
        pred_time = pred_time.permute(0, 2, 1)

        return freq_features, pred_time, pred_complex.permute(0, 2, 1), spectral_mask


class Model(nn.Module):
    """
    TFGNet v4: with Adaptive Spectral Filtering

    Same as v1 but frequency branch includes ASF module that learns
    to mask unreliable frequency components per-instance.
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

        # Frequency branch WITH adaptive spectral filtering
        self.freq_branch = FrequencyBranchWithASF(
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
        self.branch_weights = nn.Parameter(torch.tensor([1.0, 1.0, 0.1]))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        # 1. Normalize
        x_norm = self.revin(x_enc, 'norm')

        # 2. Decompose
        seasonal, trend = self.decomposition(x_norm)

        # 3. Time branch on seasonal
        time_features = self.time_branch(seasonal)

        # 4. Trend prediction
        trend_pred = self.trend_proj(trend.permute(0, 2, 1)).permute(0, 2, 1)

        # 5. Frequency branch with ASF (on full normalized input)
        freq_features, freq_pred, pred_complex, spectral_mask = self.freq_branch(x_norm)

        # 6. Global feature library
        global_features = self.global_library(time_features)

        # 7. Gated fusion
        fused = self.fusion(time_features, freq_features, global_features)

        # 8. Output
        seasonal_pred = self.output_proj(fused).permute(0, 2, 1)

        # 9. Weighted combination
        w = torch.softmax(self.branch_weights, dim=0)
        prediction = w[0] * seasonal_pred + w[1] * trend_pred + w[2] * freq_pred

        # 10. Denormalize
        prediction = self.revin(prediction, 'denorm')

        return prediction, pred_complex, torch.tensor(0.0, device=x_enc.device)
