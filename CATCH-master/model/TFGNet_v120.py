"""
TFGNet v120: v105 + Lightweight Channel Mixing

Key insight: v105 uses channel-independent (CI) processing, which means
cross-variable dependencies are completely ignored. The huge ETTh2 gap
(0.275 vs 0.229 SOTA) vs tiny ETTh1 gap (0.358 vs 0.355) suggests
cross-channel information matters heavily for ETTh2.

Approach: Hybrid CI/CD
1. Full v105 CI backbone processes each channel independently
2. After CI predictions, a lightweight ChannelMixer operates across variables
3. Residual: final = CI_output + learnable_scale * CD_correction

The ChannelMixer uses multi-head attention over the C=7 variable dimension,
with pred_len as the feature dimension. This is similar to iTransformer's
inverted attention but applied as a post-processing refinement.

~150K params (+5K for channel mixing).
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
    def __init__(self, seq_len):
        super().__init__()
        self.freq_len = seq_len // 2 + 1
        init_weights = torch.zeros(self.freq_len)
        for k in range(self.freq_len):
            init_weights[k] = -math.log(1.0 + k)
        self.gate = nn.Parameter(init_weights)

    def forward(self, x_freq):
        g = torch.sigmoid(self.gate)
        trend = x_freq * g
        seasonal = x_freq * (1 - g)
        return trend, seasonal


class FiLMGenerator(nn.Module):
    def __init__(self, cond_dim, d_model):
        super().__init__()
        self.gamma_net = nn.Linear(cond_dim, d_model)
        self.beta_net = nn.Linear(cond_dim, d_model)
        nn.init.zeros_(self.gamma_net.weight)
        nn.init.ones_(self.gamma_net.bias)
        nn.init.zeros_(self.beta_net.weight)
        nn.init.zeros_(self.beta_net.bias)

    def forward(self, cond):
        gamma = self.gamma_net(cond)
        beta = self.beta_net(cond)
        return gamma, beta


class ConditionalMixerBlock(nn.Module):
    def __init__(self, n_tokens, d_model, cond_dim=4, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.film1 = FiLMGenerator(cond_dim, d_model)
        self.token_mix = nn.Sequential(
            nn.Linear(n_tokens, n_tokens),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.film2 = FiLMGenerator(cond_dim, d_model)
        self.channel_mix = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, cond):
        h = self.norm1(x)
        gamma1, beta1 = self.film1(cond)
        h = h * gamma1.unsqueeze(1) + beta1.unsqueeze(1)
        h = self.token_mix(h.transpose(-1, -2)).transpose(-1, -2)
        x = x + h
        h = self.norm2(x)
        gamma2, beta2 = self.film2(cond)
        h = h * gamma2.unsqueeze(1) + beta2.unsqueeze(1)
        h = self.channel_mix(h)
        x = x + h
        return x


class ConditionalPatchMLP(nn.Module):
    def __init__(self, seq_len, pred_len, patch_size=16, d_model=64, n_layers=2, cond_dim=4, dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        self.pred_len = pred_len
        self.n_patches = seq_len // patch_size
        self.n_out_patches = max(1, (pred_len + patch_size - 1) // patch_size)

        self.patch_embed = nn.Linear(patch_size, d_model)
        self.mixer = nn.ModuleList([
            ConditionalMixerBlock(self.n_patches, d_model, cond_dim, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.temporal_proj = nn.Linear(self.n_patches, self.n_out_patches)
        self.patch_decode = nn.Linear(d_model, patch_size)

    def forward(self, x, cond):
        B, T = x.shape
        x_trim = x[:, :self.n_patches * self.patch_size]
        patches = x_trim.reshape(B, self.n_patches, self.patch_size)
        h = self.patch_embed(patches)
        for block in self.mixer:
            h = block(h, cond)
        h = self.norm(h)
        h = self.temporal_proj(h.permute(0, 2, 1)).permute(0, 2, 1)
        y_patches = self.patch_decode(h)
        y = y_patches.reshape(B, -1)[:, :self.pred_len]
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


class AdaptiveGating(nn.Module):
    def __init__(self, pred_len, d_hidden=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, pred_len),
        )
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, stats):
        return self.net(stats)


class ChannelMixer(nn.Module):
    """Lightweight cross-channel mixing via multi-head attention.

    Operates on (B, C, pred_len) — attention across C variables,
    with pred_len as the feature dimension.
    For C=7, this is tiny: 7x7 attention matrix.
    """
    def __init__(self, n_vars, pred_len, n_heads=1, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = pred_len // n_heads
        self.pred_len = pred_len

        self.norm = nn.LayerNorm(pred_len)
        self.qkv = nn.Linear(pred_len, 3 * pred_len)
        self.out_proj = nn.Linear(pred_len, pred_len)
        self.dropout = nn.Dropout(dropout)

        # Initialize near-identity so channel mixing starts small
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        """x: (B, C, pred_len) → (B, C, pred_len)"""
        B, C, P = x.shape
        h = self.norm(x)

        qkv = self.qkv(h).reshape(B, C, 3, self.n_heads, self.d_head)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, C, d_head)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, C, P)
        out = self.out_proj(out)

        return x + self.scale * out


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
        self.disentangler = FrequencyDisentangler(self.seq_len)

        self.time_branch = ConditionalPatchMLP(
            self.seq_len, self.pred_len,
            patch_size=patch_size, d_model=d_model,
            n_layers=n_layers, cond_dim=4, dropout=dropout,
        )
        self.trend_linear = nn.Linear(self.seq_len, self.pred_len)

        self.reim_block = ReImBlock(
            self.freq_len, self.target_freq_len,
            d_hidden=min(d_model, 64),
        )
        n_freq = min(25, self.freq_len)
        self.freq_extrap = FrequencyExtrapolation(
            self.seq_len, self.pred_len,
            n_freq=n_freq, d_hidden=min(d_model, 32),
        )

        self.eia_gate = AdaptiveGating(self.pred_len, d_hidden=16)
        self.freq_gate_net = AdaptiveGating(self.pred_len, d_hidden=16)
        self.tgb_gate = AdaptiveGating(self.pred_len, d_hidden=16)

        self.eia_bias = nn.Parameter(torch.zeros(self.pred_len))
        self.freq_bias = nn.Parameter(torch.zeros(self.pred_len))
        self.tgb_bias = nn.Parameter(torch.zeros(1))

        self.tgb = TemporalGradientBlock(
            self.seq_len, self.pred_len,
            d_hidden=min(32, d_model // 2),
        )

        # Channel mixing: attention across variables
        self.channel_mixer = ChannelMixer(
            self.n_vars, self.pred_len,
            n_heads=1, dropout=dropout,
        )

    def _select_patch_size(self):
        T = self.seq_len
        for ps in [24, 16, 12, 8]:
            if T // ps >= 4:
                return ps
        return max(4, T // 6)

    def _compute_input_stats(self, x):
        std = x.std(dim=-1, keepdim=True)
        diff = x[:, 1:] - x[:, :-1]
        trend_slope = diff.mean(dim=-1, keepdim=True)
        volatility = diff.std(dim=-1, keepdim=True)
        x_f32 = x.float()
        X_f = torch.fft.rfft(x_f32, dim=-1)
        spectral_energy = X_f.abs().mean(dim=-1, keepdim=True)
        stats = torch.cat([std, trend_slope, volatility, spectral_energy], dim=-1)
        return stats

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        input_stats = self._compute_input_stats(x_ci)

        x_f32 = x_ci.float()
        X_freq = torch.fft.rfft(x_f32, dim=-1)
        trend_freq, seasonal_freq = self.disentangler(X_freq)

        trend_time = torch.fft.irfft(trend_freq, n=T, dim=-1)
        y_trend_mlp = self.time_branch(trend_time, input_stats)
        y_trend_res = self.trend_linear(trend_time)
        y_trend = y_trend_mlp + y_trend_res

        Y_season_freq = self.reim_block(seasonal_freq)
        y_reim = torch.fft.irfft(Y_season_freq, n=self.pred_len, dim=-1)
        seasonal_time = torch.fft.irfft(seasonal_freq, n=T, dim=-1)
        y_extrap = self.freq_extrap(seasonal_time)

        fg = torch.sigmoid(self.freq_gate_net(input_stats) + self.freq_bias)
        y_seasonal = fg * y_reim + (1 - fg) * y_extrap

        y_gradient = self.tgb(x_ci)

        beta = torch.sigmoid(self.eia_gate(input_stats) + self.eia_bias)
        tgb_scale = torch.sigmoid(self.tgb_gate(input_stats) + self.tgb_bias)

        y = 2.0 * (beta * y_trend + (1 - beta) * y_seasonal) + tgb_scale * y_gradient

        # Reshape to (B, C, pred_len) for channel mixing
        y = y.reshape(B, C, self.pred_len)

        # Cross-channel mixing
        y = self.channel_mixer(y)

        y = y.permute(0, 2, 1)  # (B, pred_len, C)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
