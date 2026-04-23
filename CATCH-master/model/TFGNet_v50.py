"""
TFGNet v50: v46 + CNN Seasonal Sub-Branch (xPatch-inspired)

Key changes from v46:
1. **CNN Seasonal Sub-Branch**: A 1D dilated CNN that processes the seasonal
   time-domain signal in parallel with the frequency-domain branch.
   Frequency methods capture periodic patterns well (hence v46 beats xPatch at
   pred=720) but miss local shape variations. CNN captures these non-linear
   local patterns that the freq branch smooths out.

2. **Triple-gate seasonal fusion**: The seasonal output is a learned combination
   of ReIm (full-spectrum freq), FreqExtrap (top-K freq), and CNN (time-domain).
   This gives the model three complementary views of seasonal patterns.

3. Keeps all v46 components: Freq Disentangler, PatchMLP, EIA, TGB.

Inspired by xPatch (AAAI 2025): dual-stream MLP+CNN for trend/seasonal.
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


class FrequencyDisentangler(nn.Module):
    """Learnable frequency-domain decomposition.

    Uses a per-frequency sigmoid gate to split the spectrum into trend
    (smooth/low-frequency-biased) and seasonal (periodic) components.
    Initialized with Sobolev decay: trend weight decreases with frequency index.
    """
    def __init__(self, seq_len):
        super().__init__()
        self.freq_len = seq_len // 2 + 1
        # Sobolev decay initialization: w(k) = -log(1 + k)
        # Low frequencies get high sigmoid → trend; high frequencies → seasonal
        init_weights = torch.zeros(self.freq_len)
        for k in range(self.freq_len):
            init_weights[k] = -math.log(1.0 + k)
        self.gate = nn.Parameter(init_weights)

    def forward(self, x_freq):
        """
        x_freq: (B, freq_len) complex tensor
        Returns: trend_freq, seasonal_freq (both complex)
        """
        g = torch.sigmoid(self.gate)  # (freq_len,)
        trend = x_freq * g
        seasonal = x_freq * (1 - g)
        return trend, seasonal


class MixerBlock(nn.Module):
    def __init__(self, n_tokens, d_model, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.token_mix = nn.Sequential(
            nn.Linear(n_tokens, n_tokens),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.channel_mix = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        h = self.norm1(x)
        h = self.token_mix(h.transpose(-1, -2)).transpose(-1, -2)
        x = x + h
        h = self.norm2(x)
        h = self.channel_mix(h)
        x = x + h
        return x


class PatchMLP(nn.Module):
    def __init__(self, seq_len, pred_len, patch_size=16, d_model=64, n_layers=2, dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        self.pred_len = pred_len
        self.n_patches = seq_len // patch_size
        self.n_out_patches = max(1, (pred_len + patch_size - 1) // patch_size)

        self.patch_embed = nn.Linear(patch_size, d_model)
        self.mixer = nn.ModuleList([
            MixerBlock(self.n_patches, d_model, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.temporal_proj = nn.Linear(self.n_patches, self.n_out_patches)
        self.patch_decode = nn.Linear(d_model, patch_size)

    def forward(self, x):
        B, T = x.shape
        x_trim = x[:, :self.n_patches * self.patch_size]
        patches = x_trim.reshape(B, self.n_patches, self.patch_size)
        h = self.patch_embed(patches)
        for block in self.mixer:
            h = block(h)
        h = self.norm(h)
        h = self.temporal_proj(h.permute(0, 2, 1)).permute(0, 2, 1)
        y_patches = self.patch_decode(h)
        y = y_patches.reshape(B, -1)[:, :self.pred_len]
        return y


class ReImBlock(nn.Module):
    """Process real and imaginary parts with shared MLP weights.

    Maps from input frequency length to output frequency length.
    Shared weights = 50% fewer parameters than separate real/imag networks.
    """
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
        """
        x_complex: (B, freq_in) complex tensor
        Returns: (B, freq_out) complex tensor
        """
        with torch.amp.autocast('cuda', enabled=False):
            real_out = self.mlp(x_complex.real.float())
            imag_out = self.mlp(x_complex.imag.float())
        return torch.complex(real_out, imag_out)


class FrequencyExtrapolation(nn.Module):
    """Original top-K frequency extrapolation (from v33c).
    Good at long horizons where full-spectrum ReIm struggles."""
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
    """Temporal gradient residual correction (from v44)."""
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


class SeasonalCNN(nn.Module):
    """1D dilated CNN for seasonal time-domain patterns.
    Captures local shape variations that frequency methods miss."""
    def __init__(self, seq_len, pred_len, d_hidden=32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, d_hidden, kernel_size=7, padding=3, dilation=1),
            nn.GELU(),
            nn.Conv1d(d_hidden, d_hidden, kernel_size=5, padding=4, dilation=2),
            nn.GELU(),
            nn.Conv1d(d_hidden, d_hidden, kernel_size=3, padding=4, dilation=4),
            nn.GELU(),
        )
        self.proj = nn.Linear(seq_len, pred_len)
        self.channel_proj = nn.Linear(d_hidden, 1)

    def forward(self, x):
        """x: (BC, T)"""
        h = x.unsqueeze(1)  # (BC, 1, T)
        h = self.conv(h)  # (BC, d_hidden, T)
        h = self.channel_proj(h.permute(0, 2, 1)).squeeze(-1)  # (BC, T)
        y = self.proj(h)  # (BC, pred_len)
        return y


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        d_model = getattr(configs, 'd_model', 64)
        n_layers = getattr(configs, 'e_layers', 2)
        dropout = getattr(configs, 'dropout', 0.1)

        n_heads = getattr(configs, 'n_heads', 0)
        if n_heads >= 4 and self.seq_len // n_heads >= 4:
            patch_size = n_heads
        else:
            patch_size = self._select_patch_size()

        self.freq_len = self.seq_len // 2 + 1
        self.target_freq_len = self.pred_len // 2 + 1

        self.revin = RevIN(self.n_vars, affine=False)

        # Learnable Frequency Disentangler (replaces moving average)
        self.disentangler = FrequencyDisentangler(self.seq_len)

        # Time Branch: PatchMLP on trend (after iFFT back to time domain)
        self.time_branch = PatchMLP(
            self.seq_len, self.pred_len,
            patch_size=patch_size, d_model=d_model,
            n_layers=n_layers, dropout=dropout,
        )

        # Linear residual for trend (like FreDN's TimeMLP residual)
        self.trend_linear = nn.Linear(self.seq_len, self.pred_len)

        # Hybrid Frequency Branch: ReIm (full spectrum) + FreqExtrap (top-K)
        self.reim_block = ReImBlock(
            self.freq_len, self.target_freq_len,
            d_hidden=min(d_model, 64),
        )
        n_freq = min(25, self.seq_len // 2 + 1)
        self.freq_extrap = FrequencyExtrapolation(
            self.seq_len, self.pred_len,
            n_freq=n_freq, d_hidden=min(d_model, 32),
        )
        # CNN Seasonal Sub-Branch
        self.seasonal_cnn = SeasonalCNN(
            self.seq_len, self.pred_len,
            d_hidden=min(32, d_model // 2),
        )
        # Triple-gate: balance ReIm vs FreqExtrap vs CNN
        self.freq_gate = nn.Parameter(torch.zeros(3, self.pred_len))

        # Energy-Invariant Attention (EIA): learnable trend/seasonal balance
        # β ∈ (0,1), initialized at 0.5 (equal weight)
        self.eia_beta = nn.Parameter(torch.zeros(self.pred_len))

        # Temporal Gradient Block (from v44)
        self.tgb = TemporalGradientBlock(
            self.seq_len, self.pred_len,
            d_hidden=min(32, d_model // 2),
        )

    def _select_patch_size(self):
        T = self.seq_len
        for ps in [24, 16, 12, 8]:
            if T // ps >= 4:
                return ps
        return max(4, T // 6)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        # FFT
        x_f32 = x_ci.float()
        X_freq = torch.fft.rfft(x_f32, dim=-1)  # (BC, freq_len)

        # Learnable frequency disentanglement
        trend_freq, seasonal_freq = self.disentangler(X_freq)

        # Trend branch: iFFT → PatchMLP + linear residual
        trend_time = torch.fft.irfft(trend_freq, n=T, dim=-1)  # (BC, T)
        y_trend_mlp = self.time_branch(trend_time)
        y_trend_res = self.trend_linear(trend_time)
        y_trend = y_trend_mlp + y_trend_res

        # Seasonal branch: Triple hybrid — ReIm + FreqExtrap + CNN
        # ReIm path: full spectrum (good at mid horizons)
        Y_season_freq = self.reim_block(seasonal_freq)
        y_reim = torch.fft.irfft(Y_season_freq, n=self.pred_len, dim=-1)
        # FreqExtrap path: top-K extrapolation (good at long horizons)
        seasonal_time = torch.fft.irfft(seasonal_freq, n=T, dim=-1)
        y_extrap = self.freq_extrap(seasonal_time)
        # CNN path: local shape variations (good at mid horizons)
        y_cnn = self.seasonal_cnn(seasonal_time)
        # Triple-gated fusion: softmax over 3 branches per time step
        fg = torch.softmax(self.freq_gate, dim=0)  # (3, pred_len)
        y_seasonal = fg[0] * y_reim + fg[1] * y_extrap + fg[2] * y_cnn

        # Temporal gradient correction
        y_gradient = self.tgb(x_ci)

        # Energy-Invariant Attention (EIA) fusion
        # y = 2 × (β⊙trend + (1-β)⊙seasonal) + gradient
        beta = torch.sigmoid(self.eia_beta)  # (pred_len,)
        y = 2.0 * (beta * y_trend + (1 - beta) * y_seasonal) + y_gradient

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
