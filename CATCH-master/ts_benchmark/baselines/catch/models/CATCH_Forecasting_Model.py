import torch
import torch.nn as nn
import torch.nn.functional as F

from ts_benchmark.baselines.catch.layers.RevIN import RevIN
from ts_benchmark.baselines.catch.layers.cross_channel_Transformer import Trans_C
from ts_benchmark.baselines.catch.layers.channel_mask import channel_mask_generator

class CATCHForecastingModel(nn.Module):
    def __init__(self, configs, **kwargs):
        super(CATCHForecastingModel, self).__init__()

        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len # 新增：预测的未来步长
        self.revin_layer = RevIN(configs.c_in, affine=configs.affine, subtract_last=configs.subtract_last)
        
        # Patching
        self.patch_size = configs.patch_size
        self.patch_stride = configs.patch_stride
        self.horizon = self.seq_len
        patch_num = int((configs.seq_len - configs.patch_size) / configs.patch_stride + 1)
        self.norm = nn.LayerNorm(self.patch_size)
        
        # Backbone (保持不变，用于处理历史 seq_len 的频域特征)
        self.re_attn = True
        self.mask_generator = channel_mask_generator(input_size=configs.patch_size, n_vars=configs.c_in)
        self.frequency_transformer = Trans_C(dim=configs.cf_dim, depth=configs.e_layers, heads=configs.n_heads,
                                       mlp_dim=configs.d_ff,
                                       dim_head=configs.head_dim, dropout=configs.dropout,
                                       patch_dim=configs.patch_size * 2,
                                       horizon=self.horizon * 2, d_model=configs.d_model * 2,
                                       regular_lambda=configs.regular_lambda, temperature=configs.temperature)

        # Head (修改点：将输出目标映射为 pred_len)
        self.head_nf_f = configs.d_model * 2 * patch_num
        self.n_vars = configs.c_in
        self.individual = configs.individual
        
        # 映射到 pred_len 而不是 seq_len
        self.head_f1 = Flatten_Head(self.individual, self.n_vars, self.head_nf_f, self.pred_len,
                                    head_dropout=configs.head_dropout)
        self.head_f2 = Flatten_Head(self.individual, self.n_vars, self.head_nf_f, self.pred_len,
                                    head_dropout=configs.head_dropout)

        # 逆变换的拼接层也需要适应 pred_len
        self.ircom = nn.Linear(self.pred_len * 2, self.pred_len)
        
        # break up R&I:
        self.get_r = nn.Linear(configs.d_model * 2, configs.d_model * 2)
        self.get_i = nn.Linear(configs.d_model * 2, configs.d_model * 2)

    def forward(self, z):  # z: [bs x seq_len x n_vars]
        z = self.revin_layer(z, 'norm')

        # 1. 前向传播到频域分块
        z = z.permute(0, 2, 1)
        original_dtype = z.dtype 
        z_fft = torch.fft.fft(z.float()) 
        z1, z2 = z_fft.real.to(original_dtype), z_fft.imag.to(original_dtype)

        z1 = z1.unfold(dimension=-1, size=self.patch_size, step=self.patch_stride)
        z2 = z2.unfold(dimension=-1, size=self.patch_size, step=self.patch_stride)
        
        z1 = z1.permute(0, 2, 1, 3)
        z2 = z2.permute(0, 2, 1, 3)

        batch_size, patch_num, c_in, patch_size = z1.shape[0], z1.shape[1], z1.shape[2], z1.shape[3]

        z1 = torch.reshape(z1, (batch_size * patch_num, c_in, z1.shape[-1]))
        z2 = torch.reshape(z2, (batch_size * patch_num, c_in, z2.shape[-1]))
        z_cat = torch.cat((z1, z2), -1)

        # 2. 通道融合与自注意力
        channel_mask = self.mask_generator(z_cat)
        z, dcloss, attn_freq, v_freq = self.frequency_transformer(z_cat, channel_mask)
        
        z1 = self.get_r(z)
        z2 = self.get_i(z)

        z1 = torch.reshape(z1, (batch_size, patch_num, c_in, z1.shape[-1])).permute(0, 2, 1, 3)
        z2 = torch.reshape(z2, (batch_size, patch_num, c_in, z2.shape[-1])).permute(0, 2, 1, 3)

        # 3. 预测头 (这里输出的长度变成了 pred_len)
        z1 = self.head_f1(z1)  # z1: [bs x nvars x pred_len]
        z2 = self.head_f2(z2)  # z2: [bs x nvars x pred_len]

        complex_z = torch.complex(z1, z2)

        # 4. 逆傅里叶变换回到时域
        original_dtype = z1.dtype
        complex_z_fp32 = torch.complex(z1.float(), z2.float())
        z_ifft = torch.fft.ifft(complex_z_fp32)
        zr, zi = z_ifft.real.to(original_dtype), z_ifft.imag.to(original_dtype)
        z = self.ircom(torch.cat((zr, zi), -1)) # [bs x nvars x pred_len]

        # 5. 反归一化
        z = z.permute(0, 2, 1) # [bs x pred_len x n_vars]
        z = self.revin_layer(z, 'denorm')

        return z, complex_z.permute(0, 2, 1), dcloss, attn_freq, v_freq


class Flatten_Head(nn.Module):
    def __init__(self, individual, n_vars, nf, target_len, head_dropout=0):
        super().__init__()
        self.individual = individual
        self.n_vars = n_vars

        if self.individual:
            self.linears1 = nn.ModuleList()
            self.dropouts = nn.ModuleList()
            self.flattens = nn.ModuleList()
            for i in range(self.n_vars):
                self.flattens.append(nn.Flatten(start_dim=-2))
                self.linears1.append(nn.Linear(nf, target_len)) # 映射到 target_len
                self.dropouts.append(nn.Dropout(head_dropout))
        else:
            self.flatten = nn.Flatten(start_dim=-2)
            self.linear1 = nn.Linear(nf, nf)
            self.linear2 = nn.Linear(nf, nf)
            self.linear3 = nn.Linear(nf, nf)
            self.linear4 = nn.Linear(nf, target_len) # 映射到 target_len
            self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  
        if self.individual:
            x_out = []
            for i in range(self.n_vars):
                z = self.flattens[i](x[:, i, :, :])  
                z = self.linears1[i](z)  
                z = self.dropouts[i](z)
                x_out.append(z)
            x = torch.stack(x_out, dim=1)  
        else:
            x = self.flatten(x)
            x = F.relu(self.linear1(x)) + x
            x = F.relu(self.linear2(x)) + x
            x = F.relu(self.linear3(x)) + x
            x = self.linear4(x)
        return x