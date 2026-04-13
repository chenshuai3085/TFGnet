'''
* @author: EmpyreanMoon
*
* @create: 2024-08-25 20:20
*
* @description: various forms of frequency loss
'''

'''
* @description: Modified frequency loss for Time Series Forecasting
'''

from einops import rearrange
import torch
import numpy as np

class frequency_loss(torch.nn.Module):
    def __init__(self, configs, keep_dim=False, dim=None):
        super(frequency_loss, self).__init__()
        self.keep_dim = keep_dim
        self.dim = dim # 预测任务中，dim 默认为 None，这样 mean() 才会返回一个标量用于反向传播
        
        # 兼容参数，防止 args 中没有这些设置导致报错
        self.auxi_mode = getattr(configs, 'auxi_mode', 'fft')
        self.auxi_type = getattr(configs, 'auxi_type', 'complex')
        self.auxi_loss_type = getattr(configs, 'auxi_loss', 'MAE')
        self.module_first = getattr(configs, 'module_first', True)
        self.use_mask = getattr(configs, 'mask', False)
        self.configs = configs

        if self.auxi_mode == "fft":
            self.fft = torch.fft.fft
        elif self.auxi_mode == "rfft":
            self.fft = torch.fft.rfft
        else:
            raise NotImplementedError
            
        if self.use_mask:
            self._generate_mask()
        else:
            self.mask = None

    def _generate_mask(self):
        # 针对预测长度 pred_len 生成低通滤波器掩码
        if getattr(self.configs, 'add_noise', False) and getattr(self.configs, 'noise_amp', 0) > 0:
            seq_len = self.configs.pred_len
            cutoff_freq_percentage = self.configs.noise_freq_percentage
            if self.auxi_mode == "rfft":
                cutoff_freq = int((seq_len // 2 + 1) * cutoff_freq_percentage)
                low_pass_mask = torch.ones(seq_len // 2 + 1)
                low_pass_mask[-cutoff_freq:] = 0.
            elif self.auxi_mode == "fft":
                cutoff_freq = int(seq_len * cutoff_freq_percentage)
                low_pass_mask = torch.ones(seq_len)
                low_pass_mask[-cutoff_freq:] = 0.
            else:
                raise NotImplementedError
            self.mask = low_pass_mask.reshape(1, -1, 1)
        else:
            self.mask = None

    def forward(self, outputs, batch_y):
        # outputs: 预测的频域输出 (complex_z), 维度 [Batch, pred_len, d_model 或 n_vars]
        # batch_y: 时域真实值 (norm_target), 维度 [Batch, pred_len, n_vars]

        # 1. 预测值：如果是复数说明已经在频域，否则进行 FFT
        if outputs.is_complex():
            frequency_outputs = outputs.to(torch.complex64)
        else:
            frequency_outputs = self.fft(outputs.float(), dim=1)
            
        # 2. 真实值：在此处对 norm_target (即传进来的 batch_y) 进行 FFT
        target_fft = self.fft(batch_y.float(), dim=1)

        # 3. 计算频域差异
        if self.auxi_type == 'complex':
            loss_auxi = frequency_outputs - target_fft
        elif self.auxi_type == 'complex-phase':
            loss_auxi = (frequency_outputs - target_fft).angle()
        elif self.auxi_type == 'complex-mag-phase':
            loss_auxi_mag = (frequency_outputs - target_fft).abs()
            loss_auxi_phase = (frequency_outputs - target_fft).angle()
            loss_auxi = torch.stack([loss_auxi_mag, loss_auxi_phase])
        elif self.auxi_type == 'phase':
            loss_auxi = frequency_outputs.angle() - target_fft.angle()
        elif self.auxi_type == 'mag':
            loss_auxi = frequency_outputs.abs() - target_fft.abs()
        elif self.auxi_type == 'mag-phase':
            loss_auxi_mag = frequency_outputs.abs() - target_fft.abs()
            loss_auxi_phase = frequency_outputs.angle() - target_fft.angle()
            loss_auxi = torch.stack([loss_auxi_mag, loss_auxi_phase])
        else:
            raise NotImplementedError

        # 4. 掩码（可选）
        if self.mask is not None:
            loss_auxi = loss_auxi * self.mask.to(loss_auxi.device)

        # 5. 聚合为标量损失 (Scalar Loss)
        if self.auxi_loss_type == "MAE":
            if self.module_first:
                loss_auxi = loss_auxi.abs().mean(dim=self.dim, keepdim=self.keep_dim)
            else:
                loss_auxi = loss_auxi.mean(dim=self.dim, keepdim=self.keep_dim).abs()
        elif self.auxi_loss_type == "MSE":
            if self.module_first:
                loss_auxi = (loss_auxi.abs() ** 2).mean(dim=self.dim, keepdim=self.keep_dim)
            else:
                loss_auxi = (loss_auxi ** 2).mean(dim=self.dim, keepdim=self.keep_dim).abs()
        else:
            raise NotImplementedError
            
        return loss_auxi


class frequency_criterion(torch.nn.Module):
    def __init__(self, configs):
        super(frequency_criterion, self).__init__()
        self.metric = frequency_loss(configs, dim=1, keep_dim=True)
        self.patch_size = configs.inference_patch_size
        self.patch_stride = configs.inference_patch_stride
        self.win_size = configs.seq_len
        self.patch_num = int((self.win_size - self.patch_size) / self.patch_stride + 1)
        self.padding_length = self.win_size - (self.patch_size + (self.patch_num - 1) * self.patch_stride)

    def forward(self, outputs, batch_y):

        output_patch = outputs.unfold(dimension=1, size=self.patch_size,
                                      step=self.patch_stride)

        b, n, c, p = output_patch.shape
        output_patch = rearrange(output_patch, 'b n c p -> (b n) p c')
        y_patch = batch_y.unfold(dimension=1, size=self.patch_size, step=self.patch_stride)
        y_patch = rearrange(y_patch, 'b n c p -> (b n) p c')

        main_part_loss = self.metric(output_patch, y_patch)
        main_part_loss = main_part_loss.repeat(1, self.patch_size, 1)
        main_part_loss = rearrange(main_part_loss, '(b n) p c -> b n p c', b=b)

        end_point = self.patch_size + (self.patch_num - 1) * self.patch_stride - 1
        start_indices = np.array(range(0, end_point, self.patch_stride))
        end_indices = start_indices + self.patch_size

        indices = torch.tensor([range(start_indices[i], end_indices[i]) for i in range(n)]).unsqueeze(0).unsqueeze(-1)
        indices = indices.repeat(b, 1, 1, c).to(main_part_loss.device)
        main_loss = torch.zeros((b, n, self.win_size - self.padding_length, c)).to(main_part_loss.device)
        main_loss.scatter_(dim=2, index=indices, src=main_part_loss)

        non_zero_cnt = torch.count_nonzero(main_loss, dim=1)
        main_loss = main_loss.sum(1) / non_zero_cnt

        if self.padding_length > 0:
            padding_loss = self.metric(outputs[:, -self.padding_length:, :], batch_y[:, -self.padding_length:, :])
            padding_loss = padding_loss.repeat(1, self.padding_length, 1)
            total_loss = torch.concat([main_loss, padding_loss], dim=1)
        else:
            total_loss = main_loss
        return total_loss