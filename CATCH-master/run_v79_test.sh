#!/bin/bash
# v79: Residual Correction Architecture
# Frequency branch = PRIMARY predictor, PatchMLP = residual correction
# No decomposition - bypasses disentangler collapse entirely
# Test with Config F recipe (lr=0.0005, ep30, pat5)

GPU=0

echo "========== v79: Residual Correction + Config F recipe =========="
for pred_len in 96 192 336 720; do
    echo "=== ETTh1 pred=${pred_len} v79 ==="
    python -u run.py \
        --is_training 1 \
        --root_path ./data/ \
        --data_path ETTh1.csv \
        --model_id ETTh1_336_${pred_len}_v79 \
        --model TFGNet_v79 \
        --data ETTh1 \
        --features M \
        --seq_len 336 \
        --label_len 168 \
        --pred_len ${pred_len} \
        --e_layers 2 \
        --d_model 64 \
        --d_ff 256 \
        --n_heads 24 \
        --dropout 0.1 \
        --batch_size 32 \
        --learning_rate 0.0005 \
        --train_epochs 30 \
        --patience 5 \
        --lradj cosine \
        --loss ATAN_MAE \
        --use_amp \
        --des "v79_residual_correction" \
        --gpu ${GPU}
done

echo "=== v79 RESULTS ==="
echo "v46 original: 96=0.367, 192=0.404, 336=0.429, 720=0.435"
echo "xPatch:       96=0.355, 192=0.381, 336=0.398, 720=0.446"
