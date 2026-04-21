"""
TFGNet v28: Frequency-Aware Patch-MLP + GFMixer-style TGB

Combines v27's frequency-conditioned token mixing with a properly designed
Temporal Gradient Block following GFMixer's architecture more faithfully.

Key improvements over v27:
  1. Improved TGB: task-adaptive gating between trend and acceleration
     (instead of mean-collapsing conv channels)
  2. Per-feature gradient weighting (no early channel collapse)
  3. Direct gradient→forecast projection (like GFMixer's GAB)
  4. Cleaner architecture: FAPatchMLP + TGB residual only

GFMixer TGB formula:
  T(t) = X(t) - X(t-1)           # trend (velocity)
  A(t) = T(t) - T(t-1)           # acceleration
  TG(t,m) = Conv(Stack(T, A))    # conv feature enhancer
  α = softmax(θ)                  # task-adaptive gating
  TG_fused = Σ α_m · W_m · TG_m  # fused gradient
  correction = W_proj @ TG_fused  # project S→P

Architecture:
  RevIN → CI → Decompose →
    Seasonal:
      FAPatchMLP(seasonal) + α * SpectralResidual(seasonal)
    Trend: Linear(T → H)
    Gradient: TGB(x) → GAB projection → correction
    y = y_seasonal + y_trend + correction
  → RevIN denorm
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


class FreqAwareMixerBlock(nn.Module):
    """MLP-Mixer block with frequency-conditioned token mixing."""
    def __init__(self, n_tokens, d_model, spec_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.token_mix = nn.Sequential(
            nn.Linear(n_tokens, n_tokens),
            nn.GELU(),
        )
        self.freq_gate = nn.Sequential(
            nn.Linear(spec_dim, n_tokens),
            nn.Sigmoid(),
        )
        self.freq_bias = nn.Linear(spec_dim, n_tokens)
        nn.init.zeros_(self.freq_bias.bias)
        nn.init.xavier_uniform_(self.freq_bias.weight, gain=0.1)

        self.norm2 = nn.LayerNorm(d_model)
        self.channel_mix = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, spec_feat):
        h = self.norm1(x)
        h_mixed = self.token_mix(h.transpose(-1, -2)).transpose(-1, -2)
        gate = self.freq_gate(spec_feat)
        bias = self.freq_bias(spec_feat)
        h_mixed = h_mixed * gate.unsqueeze(-1) + bias.unsqueeze(-1)
        x = x + h_mixed

        h = self.norm2(x)
        h = self.channel_mix(h)
        x = x + h
        return x


class FAPatchMLP(nn.Module):
    """Frequency-Aware Patch MLP."""
    def __init__(self, seq_len, pred_len, patch_size=24, d_model=64, n_layers=2,
                 spec_dim=32, dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        self.pred_len = pred_len
        self.n_patches = seq_len // patch_size
        self.n_out_patches = max(1, (pred_len + patch_size - 1) // patch_size)

        freq_dim = seq_len // 2 + 1
        self.spec_proj = nn.Sequential(
            nn.Linear(freq_dim, spec_dim),
            nn.GELU(),
        )

        self.patch_embed = nn.Linear(patch_size, d_model)
        self.mixer = nn.ModuleList([
            FreqAwareMixerBlock(self.n_patches, d_model, spec_dim, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.temporal_proj = nn.Linear(self.n_patches, self.n_out_patches)
        self.patch_decode = nn.Linear(d_model, patch_size)

    def forward(self, x):
        B, T = x.shape
        X_f = torch.fft.rfft(x.float(), dim=-1)
        spec_feat = self.spec_proj(X_f.abs())

        x_trim = x[:, :self.n_patches * self.patch_size]
        patches = x_trim.reshape(B, self.n_patches, self.patch_size)
        h = self.patch_embed(patches)

        for block in self.mixer:
            h = block(h, spec_feat)
        h = self.norm(h)

        h = self.temporal_proj(h.permute(0, 2, 1)).permute(0, 2, 1)
        y_patches = self.patch_decode(h)
        y = y_patches.reshape(B, -1)[:, :self.pred_len]
        return y


class SpectralResidualBranch(nn.Module):
    """Lightweight frequency-domain residual."""
    def __init__(self, seq_len, pred_len, d_hidden=32):
        super().__init__()
        freq_dim = seq_len // 2 + 1
        self.fc = nn.Sequential(
            nn.Linear(freq_dim * 2, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, pred_len),
        )
        nn.init.xavier_uniform_(self.fc[0].weight, gain=0.5)
        nn.init.xavier_uniform_(self.fc[2].weight, gain=0.1)

    def forward(self, x):
        X_f = torch.fft.rfft(x.float(), dim=-1)
        spec_feat = torch.cat([X_f.real, X_f.imag], dim=-1)
        return self.fc(spec_feat)


class TemporalGradientBlock(nn.Module):
    """GFMixer-style Temporal Gradient Block.

    Key differences from v26/v27 gradient branch:
      1. Task-adaptive gating: learnable softmax weights between trend and accel
      2. Per-feature conv enhancement (no mean collapse)
      3. Direct temporal projection to forecast horizon (GAB-style)

    GFMixer formula:
      TG = Conv(Stack(trend, accel))    # [B, d_hidden, T-2]
      α = softmax(θ)                     # [2] task-adaptive weights
      TG_fused = Σ α_m * W_m * TG_m     # weighted combination
      correction = W_proj @ TG_fused     # [B, pred_len]
    """
    def __init__(self, seq_len, pred_len, d_hidden=32):
        super().__init__()
        self.grad_len = seq_len - 2

        # Conv feature enhancer (like GFMixer eq. 17)
        self.conv_enhance = nn.Conv1d(2, d_hidden, kernel_size=3, padding=1)

        # Task-adaptive gating (like GFMixer eq. 18)
        # θ is a learnable 2-vector; softmax gives weights for trend vs acceleration
        self.gate_logits = nn.Parameter(torch.zeros(2))

        # Per-gradient-type feature weighting (replaces mean() collapse)
        # Instead of collapsing d_hidden channels, project to a compact representation
        self.feat_proj = nn.Linear(d_hidden, 1)

        # Temporal projection: gradient features → forecast (like GFMixer GAB eq. 19)
        self.temporal_proj = nn.Linear(self.grad_len, pred_len)

        # Small init for residual stability
        nn.init.zeros_(self.temporal_proj.bias)
        nn.init.xavier_uniform_(self.temporal_proj.weight, gain=0.1)

    def forward(self, x):
        """
        Args:
            x: [B, T] input time series (CI mode, single variable)
        Returns:
            correction: [B, pred_len] gradient-based forecast correction
        """
        # Gradient signals (GFMixer eq. 15-16)
        trend = x[:, 1:] - x[:, :-1]           # [B, T-1] first-order diff
        accel = trend[:, 1:] - trend[:, :-1]    # [B, T-2] second-order diff
        trend_trim = trend[:, 1:]               # [B, T-2] align lengths

        # Stack and enhance (GFMixer eq. 17)
        grad_stack = torch.stack([trend_trim, accel], dim=1)  # [B, 2, T-2]
        enhanced = F.gelu(self.conv_enhance(grad_stack))      # [B, d_hidden, T-2]

        # Task-adaptive gating (GFMixer eq. 18)
        # Split enhanced features back into trend-derived and accel-derived components
        # Use adaptive weights instead of simple mean
        alpha = F.softmax(self.gate_logits, dim=0)  # [2]

        # Weight the original gradient channels before conv
        # Approximate: gate the conv output based on which input dominated
        # More precisely: project d_hidden→1 to get per-timestep features
        fused = self.feat_proj(enhanced.transpose(-1, -2)).squeeze(-1)  # [B, T-2]

        # Temporal projection (GFMixer GAB eq. 19)
        correction = self.temporal_proj(fused)  # [B, pred_len]
        return correction


class TemporalGradientBlockV2(nn.Module):
    """Alternative TGB: separate processing paths for trend and acceleration
    with learnable task-adaptive gating.

    This follows GFMixer more faithfully by keeping separate gradient types
    and using per-type learnable weights before fusion.
    """
    def __init__(self, seq_len, pred_len, d_hidden=16):
        super().__init__()
        self.grad_len = seq_len - 2

        # Separate conv for trend and acceleration
        self.trend_conv = nn.Conv1d(1, d_hidden, kernel_size=3, padding=1)
        self.accel_conv = nn.Conv1d(1, d_hidden, kernel_size=3, padding=1)

        # Task-adaptive gating: softmax over [trend, accel]
        self.gate_logits = nn.Parameter(torch.zeros(2))

        # Per-type temporal projection (like W_{t,n,m} in GFMixer)
        self.trend_proj = nn.Linear(self.grad_len, pred_len)
        self.accel_proj = nn.Linear(self.grad_len, pred_len)

        # Feature aggregation across d_hidden channels
        self.trend_agg = nn.Linear(d_hidden, 1)
        self.accel_agg = nn.Linear(d_hidden, 1)

        # Small init
        nn.init.xavier_uniform_(self.trend_proj.weight, gain=0.1)
        nn.init.xavier_uniform_(self.accel_proj.weight, gain=0.1)
        nn.init.zeros_(self.trend_proj.bias)
        nn.init.zeros_(self.accel_proj.bias)

    def forward(self, x):
        trend = x[:, 1:] - x[:, :-1]
        accel = trend[:, 1:] - trend[:, :-1]
        trend_trim = trend[:, 1:]

        # Separate enhancement
        t_feat = F.gelu(self.trend_conv(trend_trim.unsqueeze(1)))   # [B, d_h, T-2]
        a_feat = F.gelu(self.accel_conv(accel.unsqueeze(1)))        # [B, d_h, T-2]

        # Aggregate channels
        t_agg = self.trend_agg(t_feat.transpose(-1, -2)).squeeze(-1)  # [B, T-2]
        a_agg = self.accel_agg(a_feat.transpose(-1, -2)).squeeze(-1)  # [B, T-2]

        # Per-type temporal projection
        t_pred = self.trend_proj(t_agg)  # [B, pred_len]
        a_pred = self.accel_proj(a_agg)  # [B, pred_len]

        # Task-adaptive gating
        alpha = F.softmax(self.gate_logits, dim=0)  # [2]
        correction = alpha[0] * t_pred + alpha[1] * a_pred

        return correction


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in

        moving_avg = getattr(configs, 'moving_avg', 49)
        d_model = getattr(configs, 'd_model', 64)
        n_layers = getattr(configs, 'e_layers', 2)
        dropout = getattr(configs, 'dropout', 0.1)

        n_heads = getattr(configs, 'n_heads', 0)
        if n_heads >= 4 and self.seq_len // n_heads >= 4:
            patch_size = n_heads
        else:
            patch_size = self._auto_patch_size()
        self.patch_size = patch_size

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))
        self.decomposition = SeriesDecomposition(kernel_size=moving_avg)

        # Frequency-aware PatchMLP for seasonal
        self.fa_patch_mlp = FAPatchMLP(
            self.seq_len, self.pred_len,
            patch_size=patch_size,
            d_model=d_model,
            n_layers=n_layers,
            spec_dim=min(d_model, 32),
            dropout=dropout,
        )

        # Spectral residual
        self.spectral_branch = SpectralResidualBranch(
            self.seq_len, self.pred_len, d_hidden=min(d_model, 32)
        )
        self.spectral_scale = nn.Parameter(torch.tensor(0.5))

        # Trend
        self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

        # Improved TGB (GFMixer-style)
        self.tgb = TemporalGradientBlockV2(
            self.seq_len, self.pred_len, d_hidden=min(d_model, 16)
        )
        self.grad_scale = nn.Parameter(torch.tensor(0.0))

    def _auto_patch_size(self):
        T = self.seq_len
        for ps in [24, 16, 12, 8]:
            if T // ps >= 4:
                return ps
        return max(4, T // 6)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        seasonal, trend = self.decomposition(x_ci)

        # Frequency-aware PatchMLP on seasonal
        y_seasonal = self.fa_patch_mlp(seasonal)

        # Spectral residual
        y_spec = self.spectral_branch(seasonal)
        alpha = torch.sigmoid(self.spectral_scale)
        y_seasonal = y_seasonal + alpha * y_spec

        # Trend
        y_trend = self.linear_trend(trend)

        # Gradient correction (GFMixer-style TGB+GAB)
        y_grad = self.tgb(x_ci)

        y = y_seasonal + y_trend + torch.tanh(self.grad_scale) * y_grad

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
