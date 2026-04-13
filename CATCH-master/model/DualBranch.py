import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.pft_arch import PFA_CrossDomain_Fusion
from model.iTransformer import Model as iTransformerModel
from ts_benchmark.baselines.catch.models.CATCH_Forecasting_Model import CATCHForecastingModel
from ts_benchmark.baselines.catch.layers.RevIN import RevIN

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.configs = configs
        
        if not hasattr(configs, 'c_in'): configs.c_in = configs.enc_in
        if not hasattr(configs, 'affine'): configs.affine = 0
        if not hasattr(configs, 'subtract_last'): configs.subtract_last = 0
            
        # --- 初始化双分支 ---
        self.time_branch = iTransformerModel(configs)
        self.catch_branch = CATCHForecastingModel(configs)
        
        # --- 初始化 PFA 融合层 ---
        self.pfa_fusion = PFA_CrossDomain_Fusion(num_heads=configs.n_heads, top_k=configs.c_in // 2)

        catch_v_dim = configs.head_dim * configs.n_heads
        self.fusion_proj = nn.Linear(configs.d_model + catch_v_dim, configs.d_model)
        self.output_proj = nn.Linear(configs.d_model, configs.pred_len)

        self.revin_layer = RevIN(configs.c_in, affine=configs.affine, subtract_last=configs.subtract_last)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        _ = self.revin_layer(x_enc, 'norm')

        # ---------------- 1. 时域分支前向传播 ----------------
        _, attn_time, v_time = self.time_branch(x_enc, x_mark_enc, x_dec, x_mark_dec)

        N_vars = x_enc.shape[2]
        attn_time = attn_time[:, :, :N_vars, :N_vars]
        v_time = v_time[:, :N_vars, :, :]

        if v_time.dim() == 4 and v_time.shape[1] == self.configs.c_in:
            v_time = v_time.permute(0, 2, 1, 3)
            
        # ---------------- 2. 频域分支前向传播 ----------------
        _, complex_z, dcloss, attn_freq, v_freq = self.catch_branch(x_enc)

        B = x_enc.shape[0]
        P = attn_freq.shape[0] // B

        attn_freq = attn_freq.view(B, P, attn_freq.shape[1], attn_freq.shape[2], attn_freq.shape[3])
        v_freq = v_freq.view(B, P, v_freq.shape[1], v_freq.shape[2], v_freq.shape[3])

        attn_freq_global = attn_freq.mean(dim=1) # -> [B, H, N_vars, N_vars]
        v_freq_global = v_freq.mean(dim=1) # -> [B, H, N_vars, D_head]

        
        
        # ---------------- 3. 晚期融合 (Late Fusion) ----------------
        fused_v_time, fused_v_freq, final_attn = self.pfa_fusion(attn_time, attn_freq_global, v_time, v_freq_global)
        b, h, n, d_head_time = fused_v_time.shape
        _, _, _, d_head_freq = fused_v_freq.shape
        
        fused_v_time = fused_v_time.permute(0, 2, 1, 3).reshape(b, n, h * d_head_time)
        fused_v_freq = fused_v_freq.permute(0, 2, 1, 3).reshape(b, n, h * d_head_freq)
        
        fused_features = torch.cat([fused_v_time, fused_v_freq], dim=-1)
        fused_features = F.gelu(self.fusion_proj(fused_features))

        prediction = self.output_proj(fused_features)
        prediction = prediction.permute(0, 2, 1)
        prediction = self.revin_layer(prediction, 'denorm')

        # 返回融合后的预测值，以及 CATCH 的频域特征（用于计算频域辅助损失）
        return prediction, complex_z, dcloss