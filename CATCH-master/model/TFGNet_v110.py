"""
TFGNet v110: Multi-Resolution Frequency Bands + Cross-Band Interaction

Key insight: The single ReImBlock processes all frequency bins uniformly,
but low-frequency trend components and high-frequency detail components
have fundamentally different characteristics and should be handled differently.

Architecture changes vs v105:
1. Replace single ReImBlock with 3-band frequency processor:
   - Low band (0-10): captures trend/slow cycles, uses wider MLP
   - Mid band (10-50): captures periodic patterns, uses standard MLP
   - High band (50+): captures fast oscillations/noise, uses narrow MLP with dropout
2. Cross-band interaction via a lightweight attention between band outputs
3. Band-aware gating: let each band have its own amplitude scaling

Also uses AdamW-compatible architecture (same param interface as v105).

~155K params.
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
        return self.gamma_net(cond), self.beta_net(cond)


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
    def __init__(self, seq_len, pred_len, patch_size=16, d_model=64,
                 n_layers=2, cond_dim=4, dropout=0.1):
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
        return y_patches.reshape(B, -1)[:, :self.pred_len]


class MultiBandFreqProcessor(nn.Module):
    """Process frequency spectrum in multiple resolution bands."""
    def __init__(self, freq_in, freq_out, band_boundaries=None, d_hidden=48):
        super().__init__()
        self.freq_in = freq_in
        self.freq_out = freq_out

        if band_boundaries is None:
            b1 = min(10, freq_in // 3)
            b2 = min(50, freq_in * 2 // 3)
            band_boundaries = [b1, b2]
        self.boundaries = band_boundaries

        band_in_sizes = [
            self.boundaries[0],
            self.boundaries[1] - self.boundaries[0],
            freq_in - self.boundaries[1],
        ]
        out_b1 = min(self.boundaries[0], freq_out)
        out_b2_start = out_b1
        out_b2_end = min(self.boundaries[1], freq_out)
        out_b2 = max(1, out_b2_end - out_b2_start)
        out_b3 = max(1, freq_out - out_b2_end)

        self.band_out_sizes = [out_b1, out_b2, out_b3]

        self.band_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(band_in_sizes[0], d_hidden),
                nn.GELU(),
                nn.Linear(d_hidden, out_b1),
            ),
            nn.Sequential(
                nn.Linear(band_in_sizes[1], d_hidden),
                nn.GELU(),
                nn.Linear(d_hidden, out_b2),
            ),
            nn.Sequential(
                nn.Linear(band_in_sizes[2], d_hidden // 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(d_hidden // 2, out_b3),
            ),
        ])

        for mlp in self.band_mlps:
            for m in mlp:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=0.3)
                    nn.init.zeros_(m.bias)

        total_out = sum(self.band_out_sizes)
        self.cross_band = nn.Sequential(
            nn.Linear(total_out, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, total_out),
        )
        nn.init.xavier_uniform_(self.cross_band[0].weight, gain=0.3)
        nn.init.xavier_uniform_(self.cross_band[2].weight, gain=0.1)
        nn.init.zeros_(self.cross_band[2].bias)

        self.band_scales = nn.Parameter(torch.ones(3) / 3.0)

    def forward(self, x_complex):
        with torch.amp.autocast('cuda', enabled=False):
            x_real = x_complex.real.float()
            x_imag = x_complex.imag.float()

            b1, b2 = self.boundaries
            bands_real = [x_real[:, :b1], x_real[:, b1:b2], x_real[:, b2:]]
            bands_imag = [x_imag[:, :b1], x_imag[:, b1:b2], x_imag[:, b2:]]

            out_real_parts = []
            out_imag_parts = []
            for i, mlp in enumerate(self.band_mlps):
                out_real_parts.append(mlp(bands_real[i]))
                out_imag_parts.append(mlp(bands_imag[i]))

            out_real_cat = torch.cat(out_real_parts, dim=-1)
            out_imag_cat = torch.cat(out_imag_parts, dim=-1)

            cross_real = self.cross_band(out_real_cat)
            cross_imag = self.cross_band(out_imag_cat)

            scales = torch.softmax(self.band_scales, dim=0)
            final_real_parts = []
            final_imag_parts = []
            offset = 0
            for i in range(3):
                sz = self.band_out_sizes[i]
                s = scales[i]
                final_real_parts.append(s * out_real_parts[i] + (1 - s) * cross_real[:, offset:offset+sz])
                final_imag_parts.append(s * out_imag_parts[i] + (1 - s) * cross_imag[:, offset:offset+sz])
                offset += sz

            y_real = torch.cat(final_real_parts, dim=-1)[:, :self.freq_out]
            y_imag = torch.cat(final_imag_parts, dim=-1)[:, :self.freq_out]

        return torch.complex(y_real, y_imag)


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
        return y_full[:, self.seq_len:]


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
        return self.proj(combined) * self.scale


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

        self.multiband_freq = MultiBandFreqProcessor(
            self.freq_len, self.target_freq_len,
            d_hidden=min(d_model, 48),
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
        return torch.cat([std, trend_slope, volatility, spectral_energy], dim=-1)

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

        Y_season_freq = self.multiband_freq(seasonal_freq)
        y_multiband = torch.fft.irfft(Y_season_freq, n=self.pred_len, dim=-1)
        seasonal_time = torch.fft.irfft(seasonal_freq, n=T, dim=-1)
        y_extrap = self.freq_extrap(seasonal_time)

        fg = torch.sigmoid(self.freq_gate_net(input_stats) + self.freq_bias)
        y_seasonal = fg * y_multiband + (1 - fg) * y_extrap

        y_gradient = self.tgb(x_ci)

        beta = torch.sigmoid(self.eia_gate(input_stats) + self.eia_bias)
        tgb_scale = torch.sigmoid(self.tgb_gate(input_stats) + self.tgb_bias)

        y = 2.0 * (beta * y_trend + (1 - beta) * y_seasonal) + tgb_scale * y_gradient

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
