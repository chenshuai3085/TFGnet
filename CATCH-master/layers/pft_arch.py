import torch
import torch.nn as nn
import torch.nn.functional as F

class PFA_CrossDomain_Fusion(nn.Module):
    def __init__(self, num_heads, top_k=None):
        super(PFA_CrossDomain_Fusion, self).__init__()
        self.num_heads = num_heads
        self.top_k = top_k # 对应论文中的 K^l，保留前 k 个最重要的相关性
        self.eps = 1e-9

    def forward(self, attn_time, attn_freq, v_time, v_freq):
        """
        attn_time: 时域分支的注意力图 [B, Heads, N_vars, N_vars]
        attn_freq: 频域分支的注意力图 [B, Heads, N_vars, N_vars]
        v_time: 时域分支的 Value 特征 [B, Heads, N_vars, D_head]
        v_freq: 频域分支的 Value 特征 [B, Heads, N_vars, D_head]
        """
        # 1. 跨域注意力继承 (对应 PFA 的 Hadamard product)
        # 将频域的注意力作为 prior 引导时域，反之亦然，这里采用对称相乘
        attn_fused = attn_time * attn_freq
        
        # 2. 归一化 (对应论文中的 Norm 操作)
        attn_fused = attn_fused + self.eps
        denom = attn_fused.sum(dim=-1, keepdim=True)
        attn_fused = attn_fused / denom

        # 3. 渐进聚焦/稀疏化 (对应论文中的 Top-k 选择)
        # 过滤掉不相关的通道，只保留最重要的特征交互
        if self.top_k is not None and self.top_k < attn_fused.shape[-1]:
            # 获取前 k 个最大的注意力权重及索引
            topk_values, topk_indices = torch.topk(attn_fused, self.top_k, dim=-1, largest=True, sorted=False)
            
            # 为了能够直接进行标准矩阵乘法（如果不用 C++ SMM 算子），可以构造 mask
            # 在实际工程中，可以直接用 torch.zeros_like 散布回去
            mask = torch.zeros_like(attn_fused).scatter_(-1, topk_indices, 1.0)
            attn_fused = attn_fused * mask
            
            # 再次归一化
            attn_fused = attn_fused / (attn_fused.sum(dim=-1, keepdim=True) + self.eps)

        # 4. 特征聚合 (分别用融合后的纯净 Attention 聚合两个域的特征)
        # 这里对应论文中的 O^l = \Psi(A^l, V^l, I^l)
        out_time_fused = torch.matmul(attn_fused, v_time)
        out_freq_fused = torch.matmul(attn_fused, v_freq)

        return out_time_fused, out_freq_fused, attn_fused