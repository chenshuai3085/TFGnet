"""
TFGNet v8b: Frequency-Augmented Patch Transformer with Prototype Refinement

Key insight: xPatch (our target baseline, 0.355 ETTh1) works by processing
patches in BOTH time and frequency domains simultaneously. Instead of separate
branches that merge late (v7's approach, which failed), we augment each patch's
representation with its frequency content BEFORE the transformer.

Architecture:
  Input [B, T, C] → RevIN norm → Channel-independent [B*C, T]
  → Patch extraction [B*C, N, P]
  → Dual embedding: time_proj(patch) + freq_proj(FFT(patch)) [B*C, N, D]
  → Transformer Encoder (self-attention + FFN) × L layers [B*C, N, D]
  → Prototype-guided refinement: soft retrieval from learned memory [B*C, N, D]
  → Flatten + Linear → prediction [B*C, H]
  → Reshape + RevIN denorm [B, H, C]

Key differences from v8:
  1. Frequency features are embedded per-patch and added to patch embeddings
     BEFORE the transformer, not as a separate branch
  2. Prototype memory refines transformer output (post-attention correction)
  3. No separate prediction branches — single unified pathway
  4. Optional DLinear residual for stability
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


class FreqAugmentedPatchEmbedding(nn.Module):
    """
    Embed patches with both temporal and spectral features.
    Each patch gets: time_embed + freq_embed + position_embed
    """
    def __init__(self, patch_len, n_patches, d_model, dropout=0.1):
        super().__init__()
        self.patch_len = patch_len
        self.n_patches = n_patches
        freq_dim = patch_len // 2 + 1

        self.time_proj = nn.Linear(patch_len, d_model // 2)
        self.freq_proj = nn.Linear(freq_dim * 2, d_model // 2)  # real + imag
        self.combine = nn.Linear(d_model, d_model)

        self.pos_embed = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, patches_raw):
        """
        Args: patches_raw [B*C, N, P]
        Returns: h [B*C, N, D]
        """
        h_time = self.time_proj(patches_raw)  # [B*C, N, D//2]

        X_freq = torch.fft.rfft(patches_raw.float(), dim=-1)  # [B*C, N, freq_dim]
        freq_feat = torch.cat([X_freq.real, X_freq.imag], dim=-1)  # [B*C, N, freq_dim*2]
        h_freq = self.freq_proj(freq_feat)  # [B*C, N, D//2]

        h = torch.cat([h_time, h_freq], dim=-1)  # [B*C, N, D]
        h = self.combine(h)  # [B*C, N, D]
        h = h + self.pos_embed
        h = self.norm(h)
        h = self.dropout(h)
        return h


class PrototypeRefinement(nn.Module):
    """
    Post-transformer prototype-guided refinement.
    Uses the transformer output to query a learned memory of pattern refinements.
    This acts as a learned residual correction based on recognized patterns.
    """
    def __init__(self, d_model, n_prototypes, dropout=0.1):
        super().__init__()
        self.proto_keys = nn.Parameter(torch.randn(n_prototypes, d_model) * 0.02)
        self.proto_values = nn.Parameter(torch.randn(n_prototypes, d_model) * 0.02)

        self.query_proj = nn.Linear(d_model, d_model)
        self.scale = nn.Parameter(torch.tensor(0.1))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, h):
        """
        Args: h [B*C, N, D] transformer output
        Returns: refined [B*C, N, D]
        """
        q = self.query_proj(h)  # [B*C, N, D]
        q = F.normalize(q, dim=-1)
        keys = F.normalize(self.proto_keys, dim=-1)

        attn = torch.matmul(q, keys.T) / math.sqrt(q.size(-1))  # [B*C, N, K]
        attn = F.softmax(attn, dim=-1)

        correction = torch.matmul(attn, self.proto_values)  # [B*C, N, D]
        refined = self.norm(h + self.scale * correction)
        return refined


class Model(nn.Module):
    """
    TFGNet v8b: Frequency-Augmented Patch Transformer with Prototype Refinement

    Single unified pathway:
    1. Extract patches → dual time+freq embedding
    2. Transformer encoder processes frequency-aware patches
    3. Prototype refinement applies learned corrections
    4. Flatten → predict
    5. Optional DLinear residual for stability
    """
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in
        self.d_model = getattr(configs, 'd_model', 64)

        self.patch_len = getattr(configs, 'patch_size', 16)
        self.stride = getattr(configs, 'patch_stride', 8)
        self.n_patches = (self.seq_len - self.patch_len) // self.stride + 1
        n_prototypes = getattr(configs, 'n_prototypes', 32)

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))

        # Frequency-augmented patch embedding
        self.patch_embed = FreqAugmentedPatchEmbedding(
            patch_len=self.patch_len,
            n_patches=self.n_patches,
            d_model=self.d_model,
            dropout=configs.dropout,
        )

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=configs.n_heads,
            dim_feedforward=self.d_model * 4,
            dropout=configs.dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=configs.e_layers)
        self.encoder_norm = nn.LayerNorm(self.d_model)

        # Prototype refinement
        self.proto_refine = PrototypeRefinement(
            d_model=self.d_model,
            n_prototypes=n_prototypes,
            dropout=configs.dropout,
        )

        # Prediction head
        self.head = nn.Sequential(
            nn.Linear(self.n_patches * self.d_model, self.d_model * 2),
            nn.GELU(),
            nn.Dropout(configs.dropout),
            nn.Linear(self.d_model * 2, self.pred_len),
        )

        # DLinear residual (lightweight per-channel linear prediction)
        self.use_dlinear = True
        self.dlinear = nn.Linear(self.seq_len, self.pred_len)
        self.residual_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)  # [B*C, T]

        # Extract patches
        patches = x_ci.unfold(-1, self.patch_len, self.stride)  # [B*C, N, P]

        # Frequency-augmented embedding
        h = self.patch_embed(patches)  # [B*C, N, D]

        # Transformer encoder
        h = self.encoder(h)  # [B*C, N, D]
        h = self.encoder_norm(h)

        # Prototype refinement
        h = self.proto_refine(h)  # [B*C, N, D]

        # Prediction
        h_flat = h.reshape(h.size(0), -1)  # [B*C, N*D]
        y = self.head(h_flat)  # [B*C, H]

        # DLinear residual
        if self.use_dlinear:
            y_linear = self.dlinear(x_ci)  # [B*C, H]
            alpha = torch.sigmoid(self.residual_scale)
            y = alpha * y_linear + (1 - alpha) * y

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)  # [B, H, C]
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
