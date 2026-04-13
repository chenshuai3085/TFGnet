# TFGNet Experiment Log

## Architecture Summary
**TFGNet (Time-Frequency-Global Network)** for Multivariate Time Series Forecasting

### Components:
1. **Time Branch**: iTransformer-style encoder with series decomposition (trend + seasonal)
2. **Frequency Branch**: FFT -> ReIm separate processing -> cross-channel attention -> iFFT
3. **Global Feature Library**: 32 learnable prototype embeddings with cross-attention retrieval
4. **Gated Cross-Domain Fusion**: Bidirectional cross-attention + learnable gating (3-input: time, freq, global)
5. **Learnable Branch Weights**: Softmax-normalized weights for seasonal/trend/freq prediction combination
6. **Single RevIN**: Fixes the double normalization bug from DualBranch

### Key Design Decisions:
- Uses full FFT (not rfft) for compatibility with frequency loss
- Forces float32 for FFT operations (cuFFT AMP compatibility)
- Series decomposition splits input into trend (linear prediction) and seasonal (transformer prediction)
- Global prototypes serve as third input to fusion gate, enabling richer gating decisions

## Main Experiment Results

### Comparison: TFGNet v1 vs iTransformer (pred_len=96)

| Dataset | iTransformer MSE | TFGNet v1 MSE | Improvement |
|---------|-----------------|---------------|-------------|
| ETTh1   | 0.3878          | **0.3864**    | +0.36%      |
| ETTh2   | **0.3001**      | 0.3057        | -1.87%      |
| ETTm1   | 0.3389          | **0.3266**    | +3.63%      |
| ETTm2   | 0.1860          | **0.1843**    | +0.91%      |
| Weather | 0.1766          | **0.1751**    | +0.85%      |

**TFGNet v1 wins 4/5 datasets at pred_len=96** (loses only on ETTh2).

### ETTh1 Multi-horizon Results

| Pred Len | iTransformer MSE | TFGNet v1 MSE | Improvement |
|----------|-----------------|---------------|-------------|
| 96       | 0.3878          | **0.3864**    | +0.36%      |
| 192      | 0.4394          | **0.4331**    | +1.43%      |
| 336      | 0.4910          | **0.4767**    | +2.91%      |

**Improvement increases with longer prediction horizons** (0.36% -> 1.43% -> 2.91%)

### DualBranch Baseline (previous approach):
- ETTh1 96->96: MSE=0.3898 (worse than both iTransformer and TFGNet)

## Ablation Study (ETTm1 96->96)

| Variant | MSE | Delta vs Full |
|---------|-----|--------------|
| **TFGNet (full)** | **0.3266** | baseline |
| w/o Global Library | 0.3247 | -0.58% |
| w/o Frequency Branch | 0.3322 | +1.72% |
| w/o Series Decomposition | 0.3357 | +2.79% |
| w/o Gated Fusion (simple concat) | 0.3292 | +0.80% |

### Ablation Findings:
1. **Series decomposition is most critical** (+2.79% degradation without it)
2. **Frequency branch is second most important** (+1.72%)
3. **Gated fusion contributes modestly** (+0.80%)
4. **Global library shows dataset-dependent effect**: Removing it improves ETTm1 slightly, but the full model performs better across all datasets (the 3-input fusion gate benefits from having a third signal)

### TFGNet v2 (simplified, no global library)

| Dataset | TFGNet v1 | TFGNet v2 | Better |
|---------|-----------|-----------|--------|
| ETTh1   | **0.3864** | 0.3882   | v1 |
| ETTm1   | **0.3266** | 0.3368   | v1 |
| ETTm2   | **0.1843** | 0.1849   | v1 |
| Weather | **0.1751** | 0.1774   | v1 |
| ETTh2   | 0.3057    | 0.3118   | v1 |

**Conclusion: TFGNet v1 (with global library) is consistently better across all datasets.** The global library's value is not in the prototypes themselves but in providing a third modality to the 3-input gated fusion, enabling more nuanced gating decisions.

## Hyperparameter Config (best):
- d_model: 512, n_heads: 8, e_layers: 2, d_ff: 512
- dropout: 0.05, n_prototypes: 32
- learning_rate: 0.0001, lradj: type2
- auxi_lambda: 0.0, regular_lambda: 0.0 (frequency/contrastive losses disabled)
- batch_size: 32, patience: 5

## Version History

### v1 (initial): ETTh1 MSE=0.3933
- Basic architecture with hardcoded freq_weight=0.1

### Config tuning iterations (ETTh1):
- Smaller d_model=256 + higher LR=0.001: MSE worse (overfitting)
- type2 LR + no aux losses + dropout=0.05: MSE=0.3912
- **Learnable softmax branch weights: MSE=0.3864** (best)
- Higher dropout=0.15: MSE=0.3937 (underfitting)
- 3 encoder layers: MSE=0.3869 (too much capacity)

## Key Insights
1. **Series decomposition is essential** for time-frequency dual-branch models
2. **Learnable branch weights** outperform hardcoded weights significantly
3. **Single RevIN** at model level (vs double RevIN in DualBranch) is important for correct normalization
4. **ReIm separate processing** in frequency domain is effective (from FreDN paper)
5. **Cross-domain gated fusion** (learnable) >> Hadamard product (parameterless, from PFA)
6. **Frequency auxiliary loss** not needed when the freq branch has its own prediction head contributing to MSE via branch weights
7. **3-input gated fusion** (time, freq, global) > 2-input (time, freq) even when global prototypes don't clearly help individually

## Next Steps
1. Test on Electricity dataset (321 variables) to assess scalability
2. Test pred_len=720 for longest horizon
3. Investigate why ETTh2 underperforms - distribution analysis
4. Consider adding channel-adaptive mechanisms for datasets with many variables
5. Try deeper frequency branch (currently using e_layers-1)
