#!/bin/bash
# v78 (BatchNorm + affine RevIN) with Config F recipe (lr=0.0005, ep30, pat5)
# Also tests v77 (affine RevIN only) and v78 with same recipe for comparison

GPU=0

# v77: affine RevIN only (Config F recipe)
echo "========== v77: affine RevIN + Config F recipe =========="
for pred_len in 96 192 336 720; do
    echo "=== ETTh1 pred=${pred_len} v77_tuned ==="
    python -u run.py \
        --is_training 1 \
        --root_path ./data/ \
        --data_path ETTh1.csv \
        --model_id ETTh1_336_${pred_len}_v77_tuned \
        --model TFGNet_v77 \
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
        --des "v77_tuned" \
        --gpu ${GPU}
done

# v78: BatchNorm + affine RevIN (Config F recipe)
echo "========== v78: BN + affine RevIN + Config F recipe =========="
for pred_len in 96 192 336 720; do
    echo "=== ETTh1 pred=${pred_len} v78_tuned ==="
    python -u run.py \
        --is_training 1 \
        --root_path ./data/ \
        --data_path ETTh1.csv \
        --model_id ETTh1_336_${pred_len}_v78_tuned \
        --model TFGNet_v78 \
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
        --des "v78_tuned" \
        --gpu ${GPU}
done

echo "=== v77/v78 RESULTS ==="
echo "v46 original (lr=0.001, ep15): 96=0.367, 192=0.404, 336=0.429, 720=0.435"
echo "xPatch target:                 96=0.355, 192=0.381, 336=0.398, 720=0.446"
