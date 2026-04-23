#!/bin/bash
# v76: v46 + affine RevIN + d_model=128
# v77: v46 + affine RevIN only (d_model=64)

GPU=0

# v77 first (smaller, faster)
echo "========== v77: affine_revin =========="
for pred_len in 96 192 336 720; do
    echo "=== ETTh1 pred=${pred_len} v77 ==="
    python -u run.py \
        --is_training 1 \
        --root_path ./data/ \
        --data_path ETTh1.csv \
        --model_id ETTh1_336_${pred_len}_v77_affine \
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
        --learning_rate 0.001 \
        --train_epochs 15 \
        --patience 3 \
        --lradj cosine \
        --loss ATAN_MAE \
        --use_amp \
        --des "v77_affine" \
        --gpu ${GPU}
done

# v76: larger d_model=128
echo "========== v76: affine_d128 =========="
for pred_len in 96 192 336 720; do
    echo "=== ETTh1 pred=${pred_len} v76 ==="
    python -u run.py \
        --is_training 1 \
        --root_path ./data/ \
        --data_path ETTh1.csv \
        --model_id ETTh1_336_${pred_len}_v76_d128 \
        --model TFGNet_v76 \
        --data ETTh1 \
        --features M \
        --seq_len 336 \
        --label_len 168 \
        --pred_len ${pred_len} \
        --e_layers 2 \
        --d_model 128 \
        --d_ff 512 \
        --n_heads 24 \
        --dropout 0.1 \
        --batch_size 32 \
        --learning_rate 0.001 \
        --train_epochs 15 \
        --patience 3 \
        --lradj cosine \
        --loss ATAN_MAE \
        --use_amp \
        --des "v76_d128" \
        --gpu ${GPU}
done

echo "=== FINAL SUMMARY ==="
echo "v46 baseline: 96=0.367, 192=0.404, 336=0.429, 720=0.435 (avg of 4 seeds)"
echo "xPatch target: 96=0.355, 192=0.381, 336=0.398, 720=0.446"
