"""
TFGNet v37: Exponential Decomposition + CNN/Linear Dual-Stream + Frequency

Inspired by xPatch (AAAI 2025):
- Vectorized EMA decomposition (cumsum trick, fixed alpha=0.3)
- CNN stream (seasonal): depthwise-separable conv on patches
- Linear stream (trend): multi-layer linear with pooling
- Frequency branch: FrequencyExtrapolation (from v33c)
- Three-way softmax fusion gate
- RevIN + channel-independent processing

Training should use MAE + arctangent temporal weighting (--loss ATAN_MAE).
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


class EMADecomposition(nn.Module):
    """Vectorized EMA decomposition (xPatch-style cumsum trick).

    EMA: S_t = α*x_t + (1-α)*S_{t-1}, S_0 = x_0
    Vectorized via: weights[0]=(1-α)^{T-1}, weights[k>0]=α*(1-α)^{T-1-k}
    trend = cumsum(x * weights) / divisor where divisor=(1-α)^{T-1-t}
    """
    def __init__(self, alpha=0.3):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        B, T = x.shape
        alpha = self.alpha

        powers = torch.pow(
            torch.tensor(1.0 - alpha, device=x.device, dtype=torch.double),
            torch.flip(torch.arange(T, device=x.device, dtype=torch.double), dims=(0,))
        )

        weights = powers.clone()
        weights[1:] = weights[1:] * alpha

        x_double = x.double()
        trend = torch.cumsum(x_double * weights.unsqueeze(0), dim=1) / powers.unsqueeze(0)
        trend = trend.to(x.dtype)

        seasonal = x - trend
        return seasonal, trend


class CNNStream(nn.Module):
    """Depthwise-separable CNN on patches with PatchMLP-style decode."""
    def __init__(self, seq_len, pred_len, patch_size=16, stride=8, d_hidden=64, dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride
        self.pred_len = pred_len

        pad_len = max(0, stride - (seq_len - patch_size) % stride) if (seq_len - patch_size) % stride != 0 else 0
        self.pad_len = pad_len
        n_patches = (seq_len + pad_len - patch_size) // stride + 1
        self.n_patches = n_patches
        self.n_out_patches = max(1, (pred_len + patch_size - 1) // patch_size)

        self.patch_embed = nn.Sequential(
            nn.Linear(patch_size, d_hidden),
            nn.GELU(),
        )

        self.dw_conv = nn.Sequential(
            nn.Conv1d(n_patches, n_patches, kernel_size=3, padding=1, groups=n_patches),
            nn.GELU(),
        )

        self.pw_conv = nn.Sequential(
            nn.Conv1d(n_patches, n_patches, kernel_size=1),
            nn.GELU(),
        )

        self.residual_proj = nn.Linear(d_hidden, d_hidden)
        self.norm = nn.LayerNorm(d_hidden)

        self.temporal_proj = nn.Linear(n_patches, self.n_out_patches)
        self.patch_decode = nn.Linear(d_hidden, patch_size)

    def forward(self, x):
        B, T = x.shape

        if self.pad_len > 0:
            x = F.pad(x, (0, self.pad_len), mode='replicate')

        patches = x.unfold(1, self.patch_size, self.stride)

        h = self.patch_embed(patches)
        res = self.residual_proj(h)

        h = self.dw_conv(h)
        h = self.pw_conv(h) + res
        h = self.norm(h)

        h = self.temporal_proj(h.permute(0, 2, 1)).permute(0, 2, 1)
        y_patches = self.patch_decode(h)
        y = y_patches.reshape(B, -1)[:, :self.pred_len]
        return y


class LinearStream(nn.Module):
    """Simple linear mapping for trend (like DLinear)."""
    def __init__(self, seq_len, pred_len, dropout=0.1):
        super().__init__()
        self.linear = nn.Linear(seq_len, pred_len)

    def forward(self, x):
        return self.linear(x)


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
        dropout = getattr(configs, 'dropout', 0.1)

        n_heads = getattr(configs, 'n_heads', 0)
        if n_heads >= 4 and self.seq_len // n_heads >= 4:
            patch_size = n_heads
        else:
            for ps in [24, 16, 12, 8]:
                if self.seq_len // ps >= 4:
                    patch_size = ps
                    break
            else:
                patch_size = max(4, self.seq_len // 6)
        stride = patch_size // 2

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))
        self.decomposition = EMADecomposition(alpha=0.3)

        self.cnn_stream = CNNStream(
            self.seq_len, self.pred_len,
            patch_size=patch_size, stride=stride,
            d_hidden=d_model, dropout=dropout,
        )

        self.linear_stream = LinearStream(
            self.seq_len, self.pred_len, dropout=dropout,
        )

        n_freq = min(25, self.seq_len // 2 + 1)
        self.freq_branch = FrequencyExtrapolation(
            self.seq_len, self.pred_len,
            n_freq=n_freq,
            d_hidden=min(d_model, 32),
        )

        # Softmax fusion gate: 3 streams → per-timestep weights
        self.fusion_logits = nn.Parameter(torch.zeros(self.pred_len, 3))
        with torch.no_grad():
            self.fusion_logits[:, 0] = 1.0   # CNN stream bias
            self.fusion_logits[:, 1] = 0.5   # Linear stream
            self.fusion_logits[:, 2] = -1.0  # Freq stream (low initial)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        seasonal, trend = self.decomposition(x_ci)

        y_cnn = self.cnn_stream(seasonal)
        y_linear = self.linear_stream(trend)
        y_freq = self.freq_branch(seasonal)

        gate = torch.softmax(self.fusion_logits, dim=-1)  # [pred_len, 3]
        y = gate[:, 0] * y_cnn + gate[:, 1] * y_linear + gate[:, 2] * y_freq

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
