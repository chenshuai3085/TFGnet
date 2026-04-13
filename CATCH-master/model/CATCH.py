import torch
import torch.nn as nn
from ts_benchmark.baselines.catch.models.CATCH_Forecasting_Model import CATCHForecastingModel # 导入你修改好的模型

class Model(nn.Module):
    """
    包装类，为了对齐 iTransformer 框架的标准接口
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        self.configs = configs
        self.catch = CATCHForecastingModel(configs)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        # iTransformer 会传入这四个参数，但 CATCH 作为纯历史序列预测模型，只需要 x_enc
        # x_enc shape: [Batch, seq_len, n_vars]
        
        # 1. 前向传播
        pred, complex_z, dcloss = self.catch(x_enc)
        
        # 2. 返回预测结果、频域特征、聚类损失
        return pred, complex_z, dcloss