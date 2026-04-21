"""
TFGNet v9: DLinear + Spectral Self-Attention Residual

Evolution of v8c. Key improvement: replace simple FFT→MLP with spectral
self-attention that captures interactions between frequency components.

Architecture:
  Input [B, T, C] → RevIN → Channel-independent [B*C, T]
  → DLinear base: decompose → linear_seasonal + linear_trend → y_base
  → Spectral attention residual:
      FFT → per-bin projection → self-attention → per-bin prediction → weighted sum
  → Temporal local residual:
      Conv1d (captures local non-linear patterns DLinear misses)
  → Output: y_base + gate_s * y_spectral + gate_t * y_temporal → RevIN denorm

Design rationale:
- DLinear captures global linear relationships (trend/seasonal)
- Spectral attention captures frequency-domain interactions (harmonics, resonance)
- Temporal conv captures local non-linear dynamics
- Input-adaptive gating selects how much correction each branch contributes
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


class SeriesDecomposition(nn.Module):
    def __init__(self, kernel_size=25):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=padding)

    def forward(self, x):
        trend = self.avg(x.unsqueeze(1)).squeeze(1)
        seasonal = x - trend
        return seasonal, trend


class SpectralAttentionResidual(nn.Module):
    """
    Spectral self-attention: treats each frequency bin as a token,
    applies attention to capture cross-frequency interactions.

    1. FFT → complex spectrum [B*C, freq_dim]
    2. Per-bin projection: [real, imag] → d_model per bin → [B*C, freq_dim, d_model]
    3. Self-attention over frequency bins (captures harmonics, resonance)
    4. Per-bin prediction contribution + importance-weighted aggregation
    """
    def __init__(self, seq_len, pred_len, d_model=32, n_heads=2, dropout=0.1):
        super().__init__()
        freq_dim = seq_len // 2 + 1
        self.freq_dim = freq_dim

        self.freq_importance = nn.Parameter(torch.ones(freq_dim))
        self.freq_proj = nn.Linear(2, d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.freq_to_pred = nn.Linear(d_model, pred_len)

    def forward(self, x):
        X = torch.fft.rfft(x.float(), dim=-1)
        importance = torch.sigmoid(self.freq_importance)
        X = X * importance

        feat = torch.stack([X.real, X.imag], dim=-1)  # [B*C, freq_dim, 2]
        feat = self.freq_proj(feat)  # [B*C, freq_dim, d_model]

        attn_out, _ = self.attn(feat, feat, feat)
        feat = self.norm(feat + attn_out)

        ffn_out = self.ffn(feat)
        feat = self.norm2(feat + ffn_out)

        per_freq = self.freq_to_pred(feat)  # [B*C, freq_dim, pred_len]
        y = (per_freq * importance.unsqueeze(0).unsqueeze(-1)).sum(dim=1)  # [B*C, pred_len]
        return y


class TemporalConvResidual(nn.Module):
    """
    Lightweight 1D convolution for local non-linear temporal patterns.
    Captures dynamics that DLinear (global linear) and spectral (frequency-domain) miss.
    """
    def __init__(self, seq_len, pred_len, d_hidden=32, dropout=0.1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, d_hidden, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_hidden, d_hidden, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fc = nn.Linear(d_hidden, pred_len)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        h = x.unsqueeze(1)  # [B*C, 1, T]
        h = self.conv(h)  # [B*C, d_hidden, T]
        h = self.pool(h).squeeze(-1)  # [B*C, d_hidden]
        return self.fc(h)  # [B*C, pred_len]


class AdaptiveGate(nn.Module):
    """Input-adaptive gating for combining residual branches."""
    def __init__(self, seq_len, n_branches=2):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(seq_len, n_branches),
            nn.Sigmoid(),
        )
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        g = self.gate(x)  # [B*C, n_branches]
        return g * torch.tanh(self.scale) * 0.5


class Model(nn.Module):
    """
    TFGNet v9: DLinear + Spectral Attention + Temporal Conv

    Three complementary branches:
    - DLinear: Global linear (trend + seasonal)
    - Spectral attention: Global non-linear (frequency interactions)
    - Temporal conv: Local non-linear (short-range dynamics)
    """
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))
        self.decomposition = SeriesDecomposition(
            kernel_size=getattr(configs, 'moving_avg', 25)
        )

        self.linear_seasonal = nn.Linear(self.seq_len, self.pred_len)
        self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

        d_model = getattr(configs, 'd_model', 64)
        n_heads = getattr(configs, 'n_heads', 2)
        dropout = configs.dropout

        self.spectral = SpectralAttentionResidual(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
        )

        self.temporal = TemporalConvResidual(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            d_hidden=d_model // 2,
            dropout=dropout,
        )

        self.gate = AdaptiveGate(self.seq_len, n_branches=2)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        seasonal, trend = self.decomposition(x_ci)
        y_base = self.linear_seasonal(seasonal) + self.linear_trend(trend)

        y_spectral = self.spectral(x_ci)
        y_temporal = self.temporal(x_ci)

        gates = self.gate(x_ci)  # [B*C, 2]
        y = y_base + gates[:, 0:1] * y_spectral + gates[:, 1:2] * y_temporal

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
