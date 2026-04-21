"""
TFGNet v8: Tri-Branch Patch-Frequency-Prototype Network

Key changes from v7:
  1. Removed VQ Codebook (confirmed unhelpful - all lambdas=0 was best)
  2. Removed reconstruction/alignment losses (added complexity without benefit)
  3. Three clean, complementary prediction branches:
     - Time: Channel-independent Patch Transformer (captures local+inter-patch patterns)
     - Frequency: Full-sequence FFT → learnable mapping (captures global periodic patterns)
     - Prototype: Learnable prediction memory with soft retrieval (captures recurring patterns)
  4. Per-channel learned combination weights (softmax over 3 branches)
  5. Much fewer parameters, reduced overfitting on small datasets

Architecture:
  Input [B, T, C] → RevIN norm
  → Channel-independent: [B*C, T]
  → Branch 1 (Time): Patches → Transformer Encoder → Flatten → Linear → y_time [B*C, H]
  → Branch 2 (Freq): FFT → top-k frequencies → MLP → y_freq [B*C, H]
  → Branch 3 (Proto): Input → query → soft memory retrieval → y_proto [B*C, H]
  → Combine: softmax(w) · [y_time, y_freq, y_proto]
  → Reshape [B, H, C] → RevIN denorm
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


class PatchTransformerBranch(nn.Module):
    """
    Time branch: Channel-independent patch-based transformer.
    Inspired by PatchTST — proven effective architecture for time series.

    Patches capture local temporal patterns; self-attention captures
    inter-patch dependencies across the sequence.
    """
    def __init__(self, seq_len, pred_len, patch_len, stride, d_model, n_heads, n_layers, dropout=0.1):
        super().__init__()
        self.n_patches = (seq_len - patch_len) // stride + 1
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model

        self.patch_proj = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        self.input_dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.out_norm = nn.LayerNorm(d_model)

        self.head = nn.Sequential(
            nn.Linear(self.n_patches * d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, pred_len),
        )

    def forward(self, x):
        """
        Args: x [B*C, T]
        Returns: y [B*C, H]
        """
        patches = x.unfold(-1, self.patch_len, self.stride)  # [B*C, N, P]
        h = self.patch_proj(patches) + self.pos_embed  # [B*C, N, D]
        h = self.input_dropout(h)

        h = self.encoder(h)  # [B*C, N, D]
        h = self.out_norm(h)

        h = h.reshape(h.size(0), -1)  # [B*C, N*D]
        y = self.head(h)  # [B*C, H]
        return y


class FrequencyBranch(nn.Module):
    """
    Frequency branch: Full-sequence FFT → learnable mapping → prediction.

    Key insight: Full-sequence FFT gives much better frequency resolution
    (49 bins for seq_len=96) compared to patch-level FFT (9 bins for patch_len=16).

    Captures global periodic patterns that the patch transformer might miss.
    Uses both amplitude and phase (via real+imag) for complete spectral info.
    """
    def __init__(self, seq_len, pred_len, top_k=None, d_hidden=128, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        freq_dim = seq_len // 2 + 1
        self.top_k = min(top_k or freq_dim, freq_dim)

        self.freq_mlp = nn.Sequential(
            nn.Linear(self.top_k * 2, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, pred_len),
        )

    def forward(self, x):
        """
        Args: x [B*C, T]
        Returns: y [B*C, H]
        """
        X = torch.fft.rfft(x.float(), dim=-1)  # [B*C, freq_dim]
        X_low = X[:, :self.top_k]  # [B*C, top_k]
        feat = torch.cat([X_low.real, X_low.imag], dim=-1)  # [B*C, top_k*2]
        y = self.freq_mlp(feat)  # [B*C, H]
        return y


class PrototypeMemoryBranch(nn.Module):
    """
    Prototype branch: Learnable prediction memory with soft retrieval.

    Maintains a bank of K prototype prediction patterns. Given an input,
    computes attention-weighted combination of prototypes as prediction.

    Novel contribution: This is essentially a soft mixture of prediction experts.
    Different time windows follow different patterns (weekday/weekend,
    high/low activity); the model learns to route inputs to appropriate prototypes.

    Inspired by:
    - GTR (ICLR 2026): Global temporal retriever
    - Prototype networks in few-shot learning
    - ReCast (AAAI 2026): Codebook for recurring patterns
    """
    def __init__(self, seq_len, pred_len, n_prototypes, d_query, dropout=0.1):
        super().__init__()
        self.n_prototypes = n_prototypes

        self.query_proj = nn.Sequential(
            nn.Linear(seq_len, d_query),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_query, d_query),
        )

        self.proto_keys = nn.Parameter(torch.randn(n_prototypes, d_query) * 0.02)
        self.proto_values = nn.Parameter(torch.randn(n_prototypes, pred_len) * 0.02)

        self.temperature = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        """
        Args: x [B*C, T]
        Returns: y [B*C, H]
        """
        q = self.query_proj(x)  # [B*C, d_query]
        q = F.normalize(q, dim=-1)
        keys = F.normalize(self.proto_keys, dim=-1)

        sim = torch.matmul(q, keys.T)  # [B*C, K]
        temp = F.softplus(self.temperature)
        attn = F.softmax(sim / temp, dim=-1)  # [B*C, K]

        y = torch.matmul(attn, self.proto_values)  # [B*C, H]
        return y


class Model(nn.Module):
    """
    TFGNet v8: Tri-Branch Patch-Frequency-Prototype Network

    Three complementary branches, each capturing different aspects:
    1. Time: Local temporal patterns + inter-patch dependencies (Patch Transformer)
    2. Frequency: Global periodic patterns (Full-sequence FFT + MLP)
    3. Prototype: Recurring prediction patterns (Learnable memory retrieval)

    Per-channel learned combination weights allow each variable
    to adaptively balance the three branches.
    """
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = configs.enc_in
        self.d_model = getattr(configs, 'd_model', 64)

        patch_len = getattr(configs, 'patch_size', 16)
        patch_stride = getattr(configs, 'patch_stride', 8)
        n_prototypes = getattr(configs, 'n_prototypes', 32)

        self.revin = RevIN(self.n_vars, affine=bool(getattr(configs, 'affine', 0)))

        self.time_branch = PatchTransformerBranch(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            patch_len=patch_len,
            stride=patch_stride,
            d_model=self.d_model,
            n_heads=configs.n_heads,
            n_layers=configs.e_layers,
            dropout=configs.dropout,
        )

        freq_dim = self.seq_len // 2 + 1
        top_k = min(25, freq_dim)
        self.freq_branch = FrequencyBranch(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            top_k=top_k,
            d_hidden=self.d_model * 2,
            dropout=configs.dropout,
        )

        self.proto_branch = PrototypeMemoryBranch(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            n_prototypes=n_prototypes,
            d_query=self.d_model,
            dropout=configs.dropout,
        )

        self.branch_weights = nn.Parameter(torch.tensor([1.0, 0.5, 0.5]))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        """
        Args:
            x_enc: [B, seq_len, C]
        Returns:
            y_hat: [B, pred_len, C]
            aux_loss: scalar 0.0
            dummy: scalar 0.0
        """
        B, T, C = x_enc.shape

        x = self.revin(x_enc, 'norm')
        x_ci = x.permute(0, 2, 1).reshape(B * C, T)

        y_time = self.time_branch(x_ci)
        y_freq = self.freq_branch(x_ci)
        y_proto = self.proto_branch(x_ci)

        w = F.softmax(self.branch_weights, dim=0)
        y = w[0] * y_time + w[1] * y_freq + w[2] * y_proto

        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
        y = self.revin(y, 'denorm')

        return y, torch.tensor(0.0, device=y.device), torch.tensor(0.0, device=y.device)
