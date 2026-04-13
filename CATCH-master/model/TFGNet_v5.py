"""
TFGNet v5: Time-Frequency-Global Network with Residual Diffusion Refinement

Inspired by Re-Diffusion (WWW 2026): backbone prediction errors are approximately
Gaussian, making them ideal for diffusion modeling.

Two-stage training approach:
  Stage 1: Train backbone + diffusion jointly
    - Backbone MSE loss trains the main prediction
    - Diffusion noise prediction loss trains the denoiser on residuals
    - Validation uses backbone prediction only (no diffusion correction)
  Stage 2 (test time): Apply DDIM-sampled correction to backbone prediction

Architecture:
  1. TFGNet backbone (same as v1): Time + Freq + Global → initial prediction
  2. ResidualDiffusion: denoising network conditioned on fused features
  3. Output = backbone_pred (training/val) or backbone_pred + correction (test)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from model.TFGNet import (
    RevIN, SeriesDecomposition, TimeBranchEncoder,
    FrequencyBranch, GlobalFeatureLibrary, GatedCrossDomainFusion,
)


# ====================== Diffusion Components ======================

def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, 0.0001, 0.9999)


class SinusoidalPositionEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class ResidualDenoiser(nn.Module):
    """Predicts noise given noisy residual + condition + timestep."""
    def __init__(self, pred_len, d_cond, hidden_dim=256):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbedding(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.res_proj = nn.Linear(pred_len, hidden_dim)
        self.cond_proj = nn.Linear(d_cond, hidden_dim)

        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
        )
        self.out_proj = nn.Linear(hidden_dim, pred_len)

    def forward(self, x_noisy, t, condition):
        t_emb = self.time_mlp(t).unsqueeze(1).expand(-1, x_noisy.shape[1], -1)
        h = self.res_proj(x_noisy) + self.cond_proj(condition) + t_emb
        h = h + self.block1(h)
        h = h + self.block2(h)
        return self.out_proj(h)


class ResidualDiffusion(nn.Module):
    """Lightweight diffusion for residual correction (T=50, cosine schedule)."""
    def __init__(self, pred_len, d_cond, n_steps=50, hidden_dim=256):
        super().__init__()
        self.n_steps = n_steps

        betas = cosine_beta_schedule(n_steps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - alphas_cumprod))

        self.denoiser = ResidualDenoiser(pred_len, d_cond, hidden_dim)

    def q_sample(self, x_0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_0)
        sa = self.sqrt_alphas_cumprod[t][:, None, None]
        s1ma = self.sqrt_one_minus_alphas_cumprod[t][:, None, None]
        return sa * x_0 + s1ma * noise, noise

    def training_loss(self, residual, condition):
        B = residual.shape[0]
        t = torch.randint(0, self.n_steps, (B,), device=residual.device)
        noise = torch.randn_like(residual)
        x_noisy, _ = self.q_sample(residual, t, noise)
        noise_pred = self.denoiser(x_noisy, t, condition)
        return F.mse_loss(noise_pred, noise)

    @torch.no_grad()
    def ddim_sample(self, condition, shape, n_steps=10):
        """DDIM deterministic sampling."""
        device = condition.device
        step_size = max(1, self.n_steps // n_steps)
        timesteps = list(range(0, self.n_steps, step_size))
        timesteps = list(reversed(timesteps))

        x = torch.randn(shape, device=device)

        for i, t in enumerate(timesteps):
            t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)
            noise_pred = self.denoiser(x, t_batch, condition)

            alpha_t = self.alphas_cumprod[t]
            alpha_prev = self.alphas_cumprod[timesteps[i + 1]] if i + 1 < len(timesteps) else torch.tensor(1.0, device=device)

            x_0_pred = (x - torch.sqrt(1 - alpha_t) * noise_pred) / torch.sqrt(alpha_t)
            x_0_pred = torch.clamp(x_0_pred, -3.0, 3.0)
            x = torch.sqrt(alpha_prev) * x_0_pred + torch.sqrt(1 - alpha_prev) * noise_pred

        return x


# ====================== Main Model ======================

class Model(nn.Module):
    """
    TFGNet v5: TFGNet backbone + Residual Diffusion

    Key design: diffusion correction is ONLY applied during explicit testing
    (when apply_diffusion=True). During training and validation, only backbone
    prediction is used. This prevents noisy diffusion corrections from interfering
    with early stopping and backbone training.

    The diffusion module trains via its own loss (returned as dcloss),
    weighted by regular_lambda in the training loop.
    """
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in
        self.d_model = configs.d_model

        # Flag: whether to apply diffusion correction at inference
        self.apply_diffusion = False

        # ===== TFGNet Backbone (identical to v1) =====
        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))
        self.decomposition = SeriesDecomposition(kernel_size=getattr(configs, 'moving_avg', 25))

        self.time_branch = TimeBranchEncoder(
            configs.seq_len, configs.d_model, configs.n_heads,
            configs.e_layers, configs.d_ff, configs.dropout
        )
        self.trend_proj = nn.Linear(configs.seq_len, configs.pred_len)

        self.freq_branch = FrequencyBranch(
            configs.seq_len, configs.pred_len, self.n_vars,
            configs.d_model, configs.n_heads,
            max(1, configs.e_layers - 1), configs.d_ff, configs.dropout
        )

        n_prototypes = getattr(configs, 'n_prototypes', 32)
        self.global_library = GlobalFeatureLibrary(
            n_prototypes=n_prototypes,
            d_model=configs.d_model,
            n_heads=min(4, configs.n_heads),
            dropout=configs.dropout
        )

        self.fusion = GatedCrossDomainFusion(
            d_model=configs.d_model,
            dropout=configs.dropout
        )

        self.output_proj = nn.Linear(configs.d_model, configs.pred_len)
        self.branch_weights = nn.Parameter(torch.tensor([1.0, 1.0, 0.1]))

        # ===== Residual Diffusion =====
        diff_steps = getattr(configs, 'diffusion_steps', 50)
        diff_hidden = getattr(configs, 'diffusion_hidden', 256)
        self.n_inference_steps = getattr(configs, 'n_inference_steps', 10)

        self.diffusion = ResidualDiffusion(
            pred_len=configs.pred_len,
            d_cond=configs.d_model,
            n_steps=diff_steps,
            hidden_dim=diff_hidden,
        )

        # Correction weight (learned during training)
        self.correction_weight = nn.Parameter(torch.tensor(0.1))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None, target=None):
        B, T, N = x_enc.shape

        # ===== Backbone Forward =====
        x_norm = self.revin(x_enc, 'norm')
        seasonal, trend = self.decomposition(x_norm)

        time_features = self.time_branch(seasonal)
        trend_pred = self.trend_proj(trend.permute(0, 2, 1)).permute(0, 2, 1)

        freq_features, freq_pred, pred_complex = self.freq_branch(x_norm)
        global_features = self.global_library(time_features)
        fused = self.fusion(time_features, freq_features, global_features)

        seasonal_pred = self.output_proj(fused).permute(0, 2, 1)

        w = torch.softmax(self.branch_weights, dim=0)
        backbone_pred_norm = w[0] * seasonal_pred + w[1] * trend_pred + w[2] * freq_pred
        backbone_pred = self.revin(backbone_pred_norm, 'denorm')

        # ===== Diffusion =====
        diffusion_loss = torch.tensor(0.0, device=x_enc.device)

        if self.training and target is not None:
            # Compute residual in normalized space
            target_norm = self.revin(target, 'transform')
            residual = (target_norm - backbone_pred_norm).detach()  # [B, pred_len, N]
            residual = residual.permute(0, 2, 1)  # [B, N, pred_len]
            condition = fused.detach()
            diffusion_loss = self.diffusion.training_loss(residual, condition)

        # Apply diffusion correction only when explicitly enabled (testing)
        if self.apply_diffusion and not self.training:
            correction = self.diffusion.ddim_sample(
                condition=fused,
                shape=(B, N, self.pred_len),
                n_steps=self.n_inference_steps
            )  # [B, N, pred_len]
            correction = correction.permute(0, 2, 1)  # [B, pred_len, N]
            # Apply with learned weight, in normalized space
            cw = torch.clamp(self.correction_weight, 0.0, 0.5)
            corrected_norm = backbone_pred_norm + cw * correction
            prediction = self.revin(corrected_norm, 'denorm')
        else:
            prediction = backbone_pred

        return prediction, pred_complex, diffusion_loss
