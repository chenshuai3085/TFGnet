# TFGNet Experiment Log

## Architecture Summary
**TFGNet (Time-Frequency-Global Network)** for Multivariate Time Series Forecasting

### Components:
1. **Time Branch**: iTransformer-style encoder with series decomposition (trend + seasonal)
2. **Frequency Branch**: FFT -> ReIm separate processing -> cross-channel attention -> iFFT
3. **Global Feature Library**: 32 learnable prototype embeddings with cross-attention retrieval
4. **Gated Cross-Domain Fusion**: Bidirectional cross-attention + learnable gating
5. **Learnable Branch Weights**: Softmax-normalized weights for seasonal/trend/freq prediction combination
6. **Single RevIN**: Fixes the double normalization bug from DualBranch

### Key Design Decisions:
- Uses full FFT (not rfft) for compatibility with frequency loss
- Forces float32 for FFT operations (cuFFT AMP compatibility)
- Series decomposition splits input into trend (linear prediction) and seasonal (transformer prediction)
- Global prototypes capture recurring patterns across the dataset

## Experiment Results

### Comparison: TFGNet vs iTransformer (pred_len=96)

| Dataset | iTransformer MSE | TFGNet MSE | Improvement |
|---------|-----------------|------------|-------------|
| ETTh1   | 0.3878          | **0.3864** | +0.36%      |
| ETTh2   | **0.3001**      | 0.3057     | -1.87%      |
| ETTm1   | 0.3389          | **0.3266** | +3.63%      |
| ETTm2   | 0.1860          | **0.1843** | +0.91%      |
| Weather | 0.1766          | **0.1751** | +0.85%      |

### ETTh1 Multi-horizon Results

| Pred Len | iTransformer MSE | TFGNet MSE | Improvement |
|----------|-----------------|------------|-------------|
| 96       | 0.3878          | **0.3864** | +0.36%      |
| 192      | 0.4394          | **0.4331** | +1.43%      |
| 336      | 0.4910          | **0.4767** | +2.91%      |

### Observations:
1. TFGNet wins 4/5 datasets at pred_len=96 (loses only on ETTh2)
2. Improvement increases with longer prediction horizons (0.36% -> 1.43% -> 2.91%)
3. ETTh2 appears to have distribution characteristics where the extra model capacity hurts
4. ETTm1 shows the largest improvement (+3.63%), suggesting the model benefits more from minutely data with stronger periodic patterns

### Hyperparameter Config (best):
- d_model: 512, n_heads: 8, e_layers: 2, d_ff: 512
- dropout: 0.05, n_prototypes: 32
- learning_rate: 0.0001, lradj: type2
- auxi_lambda: 0.0, regular_lambda: 0.0 (frequency/contrastive losses disabled)
- batch_size: 32, patience: 5

### DualBranch Baseline (for reference):
- ETTh1 96->96: MSE=0.3898 (worse than both iTransformer and TFGNet)

## Version History

### v1 (initial): MSE=0.3933
- Fixed hardcoded freq_weight=0.1
- Basic architecture

### v2: MSE worse
- Tried smaller d_model=256 + higher LR=0.001 -> overfitting

### v3: MSE=0.3912
- type2 LR schedule, no aux losses, dropout=0.05

### v4 (best): MSE=0.3864
- Added learnable softmax branch weights
- type2 LR schedule

### v5: MSE=0.3937
- Higher dropout=0.15 -> underfitting

### v6: MSE=0.3869
- 3 encoder layers -> too much capacity

## Next Steps
1. Ablation study: remove each component (global library, freq branch, decomposition) individually
2. Try larger datasets (Electricity, Traffic) with more variables
3. Investigate ETTh2 failure - possibly needs dataset-specific tuning
4. Consider adding frequency loss back with proper tuning
5. Try gradient accumulation for effective larger batch size
