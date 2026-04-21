"""
TFGNet v17b: Prototype-Adaptive DLinear + Spectral Residual

Enhanced prototype approach: instead of just adding a prototype correction,
use prototypes to GENERATE the DLinear weights adaptively.

Key idea: Learn K "expert" DLinear weight matrices. Route input to experts
via spectral prototype similarity. The prediction uses a mixture of expert weights.

y_seasonal = (Σ w_k * W_k) * seasonal, where w_k = softmax(sim(x, proto_k))

This gives input-dependent linear weights without full hypernetwork cost:
- K=8 experts with T×H weights each = 8 × 96 × 96 = 73,728 total
- But these are shared across all channels and batches
- Much cheaper than PatchTST's attention (which is applied per-token)

Inspired by:
- Mixture of Experts (Shazeer et al.)
- Prototype Networks (Snell et al.)
- Hypernetworks (Ha et al.)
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


class PrototypeMoEPredictor(nn.Module):
    """Mixture of Expert DLinear weights, routed by spectral prototypes."""
    def __init__(self, seq_len, pred_len, n_experts=8, temperature=1.0):
        super().__init__()
        freq_dim = seq_len // 2 + 1
        self.n_experts = n_experts
        self.temperature = temperature

        self.prototypes = nn.Parameter(torch.randn(n_experts, freq_dim * 2) * 0.1)
        self.expert_weights = nn.Parameter(torch.randn(n_experts, pred_len, seq_len) * 0.01)
        self.expert_biases = nn.Parameter(torch.zeros(n_experts, pred_len))

    def forward(self, seasonal):
        """seasonal: [B*C, T] → [B*C, H]"""
        X = torch.fft.rfft(seasonal.float(), dim=-1)
        spectral_feat = torch.cat([X.real, X.imag], dim=-1)

        sim = F.cosine_similarity(
            spectral_feat.unsqueeze(1),
            self.prototypes.unsqueeze(0),
            dim=-1,
        )
        routing_weights = F.softmax(sim / self.temperature, dim=-1)

        W = torch.einsum('bk,khw->bhw', routing_weights, self.expert_weights)
        b = torch.einsum('bk,kh->bh', routing_weights, self.expert_biases)

        return torch.einsum('bhw,bw->bh', W, seasonal) + b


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
        n_experts = getattr(configs, 'n_heads', 8)

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))
        self.decomposition = SeriesDecomposition(kernel_size=moving_avg)

        self.moe_seasonal = PrototypeMoEPredictor(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            n_experts=n_experts,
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
        y_seasonal = self.moe_seasonal(seasonal)
        y_trend = self.linear_trend(trend)
        y_base = y_seasonal + y_trend

        y_residual = self.spectral_residual(x_ci)
        scale = torch.tanh(self.residual_scale) * 0.5
        y = y_base + scale * y_residual

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
