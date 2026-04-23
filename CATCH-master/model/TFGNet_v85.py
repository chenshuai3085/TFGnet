"""
TFGNet v85: xPatch Backbone + Frequency Branch + EIA Fusion

Combines the proven xPatch/interPDN backbone with our frequency branch:
1. Time branch: xPatch-style CNN+MLP dual stream with EMA decomposition
   - Non-linear stream: patch embed → BN → depthwise CNN → BN → pointwise CNN → BN → MLP head
   - Linear stream: FC → AvgPool → LN → FC → AvgPool → LN → FC
2. Frequency branch: Our ReIm + FreqExtrap (unique contribution)
3. EIA fusion: energy-invariant attention between time and frequency predictions
4. TGB: temporal gradient correction

The hypothesis: xPatch's CNN backbone is better at extracting time-domain features
than our PatchMLP, and combining it with our frequency branch should give the best
of both worlds.
"""

import math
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


class EMADecomp(nn.Module):
    """Vectorized EMA decomposition (O(1) time complexity, like xPatch)."""
    def __init__(self, alpha=0.3):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        """x: (B, T) → returns trend, seasonal both (B, T)"""
        B, T = x.shape
        powers = torch.flip(torch.arange(T, dtype=torch.float64, device=x.device), dims=(0,))
        weights = torch.pow(1 - self.alpha, powers)
        divisor = weights.clone()
        weights[1:] = weights[1:] * self.alpha
        weights = weights.unsqueeze(0)
        divisor = divisor.unsqueeze(0)
        trend = torch.cumsum(x.double() * weights, dim=1) / divisor
        trend = trend.float()
        seasonal = x - trend
        return trend, seasonal


class xPatchTimeBranch(nn.Module):
    """xPatch-style CNN+MLP dual-stream time branch.

    Seasonal → Patch + DepthwiseSeparable CNN → MLP head (non-linear stream)
    Trend → FC + AvgPool (linear stream)
    Concatenate → FC → pred_len output
    """
    def __init__(self, seq_len, pred_len, patch_len=16, stride=8, d_model=64):
        super().__init__()
        self.pred_len = pred_len
        self.patch_len = patch_len
        self.stride = stride

        # Padding
        self.pad = nn.ReplicationPad1d((0, stride))
        patch_num = (seq_len - patch_len) // stride + 2  # +1 for padding

        dim = patch_len * patch_len

        # Non-linear stream (seasonal)
        self.fc1 = nn.Linear(patch_len, dim)
        self.gelu1 = nn.GELU()
        self.bn1 = nn.BatchNorm1d(patch_num)

        self.conv1 = nn.Conv1d(patch_num, patch_num, patch_len, patch_len, groups=patch_num)
        self.gelu2 = nn.GELU()
        self.bn2 = nn.BatchNorm1d(patch_num)

        self.fc2 = nn.Linear(dim, patch_len)  # residual

        self.conv2 = nn.Conv1d(patch_num, patch_num, 1, 1)
        self.gelu3 = nn.GELU()
        self.bn3 = nn.BatchNorm1d(patch_num)

        self.flatten = nn.Flatten(start_dim=-2)
        self.fc3 = nn.Linear(patch_num * patch_len, pred_len * 2)
        self.gelu4 = nn.GELU()
        self.fc4 = nn.Linear(pred_len * 2, pred_len)

        # Linear stream (trend)
        self.fc5 = nn.Linear(seq_len, pred_len * 4)
        self.avgpool1 = nn.AvgPool1d(kernel_size=2)
        self.ln1 = nn.LayerNorm(pred_len * 2)

        self.fc6 = nn.Linear(pred_len * 2, pred_len)
        self.avgpool2 = nn.AvgPool1d(kernel_size=2)
        self.ln2 = nn.LayerNorm(pred_len // 2)

        self.fc7 = nn.Linear(pred_len // 2, pred_len)

        # Stream fusion
        self.fc8 = nn.Linear(pred_len * 2, pred_len)

    def forward(self, seasonal, trend):
        """
        seasonal: (BC, T) — seasonal component
        trend: (BC, T) — trend component
        Returns: (BC, pred_len) — time prediction
        """
        # Non-linear stream (seasonal)
        s = self.pad(seasonal)
        s = s.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        s = self.fc1(s)
        s = self.gelu1(s)
        s = self.bn1(s)

        res = self.fc2(s)

        s = self.conv1(s)
        s = self.gelu2(s)
        s = self.bn2(s)

        s = s + res

        s = self.conv2(s)
        s = self.gelu3(s)
        s = self.bn3(s)

        s = self.flatten(s)
        s = self.fc3(s)
        s = self.gelu4(s)
        s = self.fc4(s)

        # Linear stream (trend)
        t = self.fc5(trend)
        t = self.avgpool1(t)
        t = self.ln1(t)
        t = self.fc6(t)
        t = self.avgpool2(t)
        t = self.ln2(t)
        t = self.fc7(t)

        # Concatenate and project
        x = torch.cat([s, t], dim=-1)
        y = self.fc8(x)
        return y


class ReImBlock(nn.Module):
    def __init__(self, freq_in, freq_out, d_hidden=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(freq_in, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, freq_out),
        )
        nn.init.xavier_uniform_(self.mlp[0].weight, gain=0.5)
        nn.init.xavier_uniform_(self.mlp[2].weight, gain=0.1)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, x_complex):
        with torch.amp.autocast('cuda', enabled=False):
            real_out = self.mlp(x_complex.real.float())
            imag_out = self.mlp(x_complex.imag.float())
        return torch.complex(real_out, imag_out)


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


class TemporalGradientBlock(nn.Module):
    def __init__(self, seq_len, pred_len, d_hidden=32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(2, d_hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(d_hidden, d_hidden, kernel_size=3, padding=1),
        )
        self.task_gate = nn.Parameter(torch.zeros(2))
        self.proj = nn.Linear(seq_len - 1, pred_len)
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        B, T = x.shape
        trend = x[:, 1:] - x[:, :-1]
        accel = trend[:, 1:] - trend[:, :-1]
        accel = F.pad(accel, (1, 0))
        grads = torch.stack([trend, accel], dim=1)
        features = self.conv(grads)
        alpha = torch.softmax(self.task_gate, dim=0)
        gated = alpha[0] * grads[:, 0:1, :] + alpha[1] * grads[:, 1:2, :]
        combined = features.mean(dim=1) + gated.squeeze(1)
        correction = self.proj(combined) * self.scale
        return correction


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        d_model = getattr(configs, 'd_model', 64)
        dropout = getattr(configs, 'dropout', 0.1)

        self.freq_len = self.seq_len // 2 + 1
        self.target_freq_len = self.pred_len // 2 + 1

        self.revin = RevIN(self.n_vars, affine=False)

        # EMA decomposition (like xPatch/interPDN)
        self.decomp = EMADecomp(alpha=0.3)

        # xPatch-style time branch
        patch_len = 16
        stride = 8
        self.time_branch = xPatchTimeBranch(
            self.seq_len, self.pred_len,
            patch_len=patch_len, stride=stride, d_model=d_model,
        )

        # Frequency branch: ReIm + FreqExtrap (our contribution)
        self.reim_block = ReImBlock(
            self.freq_len, self.target_freq_len,
            d_hidden=min(d_model, 64),
        )
        n_freq = min(25, self.seq_len // 2 + 1)
        self.freq_extrap = FrequencyExtrapolation(
            self.seq_len, self.pred_len,
            n_freq=n_freq, d_hidden=min(d_model, 32),
        )
        self.freq_gate = nn.Parameter(torch.zeros(self.pred_len))

        # EIA fusion between time and frequency branches
        self.eia_beta = nn.Parameter(torch.zeros(self.pred_len))

        # TGB
        self.tgb = TemporalGradientBlock(
            self.seq_len, self.pred_len,
            d_hidden=min(32, d_model // 2),
        )

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        # EMA decomposition
        trend, seasonal = self.decomp(x_ci)

        # Time branch: xPatch-style dual stream
        y_time = self.time_branch(seasonal, trend)

        # Frequency branch on seasonal component
        x_f32 = seasonal.float()
        X_freq = torch.fft.rfft(x_f32, dim=-1)

        Y_freq = self.reim_block(X_freq)
        y_reim = torch.fft.irfft(Y_freq, n=self.pred_len, dim=-1)
        y_extrap = self.freq_extrap(seasonal)
        fg = torch.sigmoid(self.freq_gate)
        y_freq = fg * y_reim + (1 - fg) * y_extrap

        # TGB gradient correction
        y_gradient = self.tgb(x_ci)

        # EIA fusion
        beta = torch.sigmoid(self.eia_beta)
        y = 2.0 * (beta * y_time + (1 - beta) * y_freq) + y_gradient

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
