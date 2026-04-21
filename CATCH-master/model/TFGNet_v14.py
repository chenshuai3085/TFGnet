"""
TFGNet v14: Lightweight Patch-Attention + Spectral Residual

Key insight: DLinear's linear mapping can't capture nonlinear temporal dependencies.
PatchTST/xPatch close this gap with patch-attention but use multiple heavy layers.
We use a SINGLE lightweight attention layer over patches + our proven spectral residual.

Architecture:
  RevIN → Decompose →
  Seasonal: Patch(p, s) → Linear embed → Single-head self-attention → Flatten → Linear → pred
  Trend: Linear(T → H)
  + Spectral residual (proven ~4-9% improvement)
  → RevIN denorm

For sl=96, p=16, s=8: 11 patches. Attention over 11 tokens is O(121) — trivially cheap.
For sl=336, p=16, s=8: 41 patches. Still O(1681) — negligible cost.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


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


class PatchAttention(nn.Module):
    """Single-head self-attention over time series patches."""
    def __init__(self, seq_len, pred_len, patch_size=16, stride=8, d_model=32, dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride
        self.n_patches = (seq_len - patch_size) // stride + 1
        self.d_model = d_model

        self.patch_embed = nn.Linear(patch_size, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)

        self.qkv = nn.Linear(d_model, d_model * 3)
        self.attn_drop = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

        self.head = nn.Linear(self.n_patches * d_model, pred_len)

    def forward(self, x):
        """x: [B*C, T] → [B*C, H]"""
        B, T = x.shape

        patches = x.unfold(dimension=-1, size=self.patch_size, step=self.stride)
        z = self.patch_embed(patches) + self.pos_embed

        qkv = self.qkv(self.norm1(z))
        q, k, v = qkv.chunk(3, dim=-1)
        scale = math.sqrt(self.d_model)
        attn = torch.matmul(q, k.transpose(-2, -1)) / scale
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        z = z + torch.matmul(attn, v)

        z = z + self.ffn(self.norm2(z))

        z = z.reshape(B, self.n_patches * self.d_model)
        return self.head(z)


class SpectralResidual(nn.Module):
    def __init__(self, seq_len, pred_len, d_hidden=64, dropout=0.1):
        super().__init__()
        freq_dim = seq_len // 2 + 1
        self.freq_importance = nn.Parameter(torch.ones(freq_dim))
        self.freq_mlp = nn.Sequential(
            nn.Linear(freq_dim * 2, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, pred_len),
        )

    def forward(self, x):
        X = torch.fft.rfft(x.float(), dim=-1)
        importance = torch.sigmoid(self.freq_importance)
        X_weighted = X * importance
        feat = torch.cat([X_weighted.real, X_weighted.imag], dim=-1)
        return self.freq_mlp(feat)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        d_hidden = getattr(configs, 'd_model', 64)
        dropout = getattr(configs, 'dropout', 0.1)
        moving_avg = getattr(configs, 'moving_avg', 49)

        patch_size = 16
        stride = 8
        d_attn = min(d_hidden, 32)

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))
        self.decomposition = SeriesDecomposition(kernel_size=moving_avg)

        self.patch_attn = PatchAttention(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            patch_size=patch_size,
            stride=stride,
            d_model=d_attn,
            dropout=dropout,
        )
        self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

        self.spectral_residual = SpectralResidual(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            d_hidden=d_hidden,
            dropout=dropout,
        )
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        seasonal, trend = self.decomposition(x_ci)
        y_seasonal = self.patch_attn(seasonal)
        y_trend = self.linear_trend(trend)
        y_base = y_seasonal + y_trend

        y_residual = self.spectral_residual(x_ci)
        scale = torch.tanh(self.residual_scale) * 0.5
        y = y_base + scale * y_residual

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
