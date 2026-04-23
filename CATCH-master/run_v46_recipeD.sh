#!/bin/bash
# Config D: v46 with xPatch's EXACT training recipe including their sigmoid schedule
# This is the true apples-to-apples comparison.

GPU=0

echo "========== Config D: Exact xPatch recipe (xpatch_sigmoid) =========="
for pred_len in 96 192 336 720; do
    echo "=== ETTh1 pred=${pred_len} v46_recipeD ==="
    python -u run.py \
        --is_training 1 \
        --root_path ./data/ \
        --data_path ETTh1.csv \
        --model_id ETTh1_336_${pred_len}_v46_recipeD \
        --model TFGNet_v46 \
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
        --batch_size 2048 \
        --learning_rate 0.0001 \
        --train_epochs 100 \
        --patience 10 \
        --lradj xpatch_sigmoid \
        --loss MSE \
        --use_amp \
        --des "v46_recipeD_exact_xpatch" \
        --gpu ${GPU}
done

# Config E: xPatch recipe + ATAN_MAE (our loss, their training)
echo "========== Config E: xPatch recipe + ATAN_MAE =========="
for pred_len in 96 192 336 720; do
    echo "=== ETTh1 pred=${pred_len} v46_recipeE ==="
    python -u run.py \
        --is_training 1 \
        --root_path ./data/ \
        --data_path ETTh1.csv \
        --model_id ETTh1_336_${pred_len}_v46_recipeE \
        --model TFGNet_v46 \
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
        --batch_size 2048 \
        --learning_rate 0.0001 \
        --train_epochs 100 \
        --patience 10 \
        --lradj xpatch_sigmoid \
        --loss ATAN_MAE \
        --use_amp \
        --des "v46_recipeE_xpatch_atanmae" \
        --gpu ${GPU}
done

echo "=== CONFIG D/E RESULTS ==="
echo "v46 original:     96=0.367, 192=0.404, 336=0.429, 720=0.435"
echo "xPatch target:    96=0.355, 192=0.381, 336=0.398, 720=0.446"
echo "Config D = exact xPatch recipe (xpatch_sigmoid + MSE)"
echo "Config E = exact xPatch recipe + ATAN_MAE loss"
