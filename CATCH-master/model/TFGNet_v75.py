"""
TFGNet v75: xPatch-Inspired Architecture + Frequency Enhancement

Direct implementation of xPatch's key design choices that differ from v46:
1. Fixed EMA decomposition (alpha=0.3) instead of learnable frequency disentangler
2. xPatch-style depthwise-separable CNN block for seasonal with larger embedding (128)
3. xPatch-style MLP with AvgPool + LayerNorm for trend
4. Concatenation fusion instead of EIA
5. Learnable affine RevIN (xPatch uses this)
6. Add frequency extrapolation as a THIRD branch for long-horizon improvement

This is our closest match to xPatch's proven architecture, enhanced with
frequency-domain processing that xPatch lacks.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RevIN(nn.Module):
    def __init__(self, num_features, eps=1e-5, affine=True):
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
    """Fixed EMA decomposition (alpha=0.3 like xPatch)."""
    def __init__(self, seq_len, alpha=0.3):
        super().__init__()
        self.alpha = alpha
        self.seq_len = seq_len
        kernel_size = min(seq_len, 50)
        k = torch.arange(kernel_size, dtype=torch.float32)
        kernel = alpha * ((1 - alpha) ** k)
        kernel = kernel / kernel.sum()
        kernel = kernel.flip(0).unsqueeze(0).unsqueeze(0)
        self.register_buffer('kernel', kernel)
        self.kernel_size = kernel_size

    def forward(self, x):
        B, T = x.shape
        x_pad = F.pad(x.unsqueeze(1), (self.kernel_size - 1, 0), mode='replicate')
        trend = F.conv1d(x_pad, self.kernel).squeeze(1)
        seasonal = x - trend
        return trend, seasonal


class xPatchCNNBlock(nn.Module):
    """xPatch-style depthwise-separable CNN block for seasonal processing.

    Architecture from xPatch code:
    - Patch embedding: Linear(patch_len → embed_dim) → GELU → BN
    - Depthwise conv: Conv1d(groups=patch_num, kernel=patch_len, stride=patch_len)
    - Residual: Linear(embed_dim → patch_len)
    - Pointwise conv: Conv1d(kernel=1) → GELU → BN
    """
    def __init__(self, patch_num, patch_len, embed_dim):
        super().__init__()
        self.patch_len = patch_len
        self.embed_dim = embed_dim

        # Patch embedding
        self.patch_embed = nn.Sequential(
            nn.Linear(patch_len, embed_dim),
            nn.GELU(),
            nn.BatchNorm1d(patch_num),
        )

        # Depthwise conv: reduces embed_dim back to patch_len
        self.dw_conv = nn.Sequential(
            nn.Conv1d(patch_num, patch_num, kernel_size=patch_len,
                      stride=patch_len, groups=patch_num),
            nn.GELU(),
            nn.BatchNorm1d(patch_num),
        )

        # Residual projection
        self.residual = nn.Linear(embed_dim, patch_len)

        # Pointwise conv: mixes across patches
        self.pw_conv = nn.Sequential(
            nn.Conv1d(patch_num, patch_num, kernel_size=1, stride=1),
            nn.GELU(),
            nn.BatchNorm1d(patch_num),
        )

    def forward(self, patches):
        """
        patches: (B, patch_num, patch_len)
        Returns: (B, patch_num, patch_len)
        """
        # Embed patches to higher dim
        embedded = self.patch_embed(patches)  # (B, patch_num, embed_dim)

        # Depthwise conv: embed_dim → patch_len
        dw_out = self.dw_conv(embedded)  # (B, patch_num, patch_len)

        # Residual: embed_dim → patch_len
        res = self.residual(embedded)  # (B, patch_num, patch_len)

        # Add residual
        out = dw_out + res  # (B, patch_num, patch_len)

        # Pointwise conv
        out = self.pw_conv(out)  # (B, patch_num, patch_len)

        return out


class xPatchTrendMLP(nn.Module):
    """xPatch-style trend MLP: Linear → AvgPool → LN → ... → Linear."""
    def __init__(self, seq_len, pred_len):
        super().__init__()
        mid1 = pred_len * 4
        mid2 = pred_len * 2
        mid3 = pred_len

        self.layers = nn.Sequential(
            nn.Linear(seq_len, mid1),
            nn.GELU(),
        )
        self.pool1 = nn.AvgPool1d(kernel_size=2)
        self.norm1 = nn.LayerNorm(mid2)

        self.linear2 = nn.Linear(mid2, mid3)
        self.act2 = nn.GELU()
        self.pool2 = nn.AvgPool1d(kernel_size=2)
        self.norm2 = nn.LayerNorm(mid3 // 2)

        self.linear3 = nn.Linear(mid3 // 2, pred_len)

    def forward(self, x):
        """x: (B, seq_len) → (B, pred_len)"""
        h = self.layers(x)  # (B, pred_len*4)
        h = self.pool1(h.unsqueeze(1)).squeeze(1)  # (B, pred_len*2)
        h = self.norm1(h)
        h = self.act2(self.linear2(h))  # (B, pred_len)
        h = self.pool2(h.unsqueeze(1)).squeeze(1)  # (B, pred_len//2)
        h = self.norm2(h)
        h = self.linear3(h)  # (B, pred_len)
        return h


class FrequencyExtrapolation(nn.Module):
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

        d_model = getattr(configs, 'd_model', 64)

        # Patch config (xPatch uses P=16, S=8)
        patch_len = 16
        stride = 8
        # Number of patches (with end-padding)
        self.patch_len = patch_len
        self.stride = stride
        self.patch_num = (self.seq_len - patch_len) // stride + 1 + 1  # +1 for end-pad
        embed_dim = patch_len ** 2  # 256 for P=16 (like xPatch)

        self.revin = RevIN(self.n_vars, affine=True)  # Affine=True like xPatch

        # EMA Decomposition (fixed alpha=0.3 like xPatch)
        self.decomp = EMADecomposition(self.seq_len, alpha=0.3)

        # Seasonal Branch: xPatch CNN
        self.pad_len = self.patch_num * stride + patch_len - stride - self.seq_len
        self.cnn_block = xPatchCNNBlock(self.patch_num, patch_len, embed_dim)
        # Flatten head
        self.seasonal_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.patch_num * patch_len, self.pred_len * 2),
            nn.GELU(),
            nn.Linear(self.pred_len * 2, self.pred_len),
        )

        # Trend Branch: xPatch MLP
        self.trend_mlp = xPatchTrendMLP(self.seq_len, self.pred_len)

        # Frequency Branch: FreqExtrap on seasonal
        n_freq = min(25, self.seq_len // 2 + 1)
        self.freq_extrap = FrequencyExtrapolation(
            self.seq_len, self.pred_len,
            n_freq=n_freq, d_hidden=min(d_model, 32),
        )

        # Fusion: concat seasonal + trend + freq → pred_len
        self.fusion = nn.Linear(self.pred_len * 3, self.pred_len)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        # EMA Decomposition
        trend, seasonal = self.decomp(x_ci)

        # Trend branch: xPatch MLP
        y_trend = self.trend_mlp(trend)

        # Seasonal branch: xPatch CNN
        # Pad seasonal for even patches
        if self.pad_len > 0:
            seasonal_padded = F.pad(seasonal, (0, self.pad_len), mode='replicate')
        else:
            seasonal_padded = seasonal
        # Extract overlapping patches
        patches = seasonal_padded.unfold(1, self.patch_len, self.stride)  # (BC, patch_num, patch_len)
        cnn_out = self.cnn_block(patches)  # (BC, patch_num, patch_len)
        y_seasonal = self.seasonal_head(cnn_out)  # (BC, pred_len)

        # Frequency branch: on seasonal
        y_freq = self.freq_extrap(seasonal)

        # Concatenation fusion (xPatch style)
        y_concat = torch.cat([y_seasonal, y_trend, y_freq], dim=-1)  # (BC, pred_len*3)
        y = self.fusion(y_concat)

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
