#!/bin/bash
# CRITICAL EXPERIMENT: Test v46 with xPatch's training recipe
#
# xPatch uses: lr=0.0001, batch=2048, lradj=sigmoid, epochs=100, patience=10, MSE loss
# We use:      lr=0.001,  batch=32,   lradj=cosine,  epochs=15,  patience=3,  ATAN_MAE
#
# This tests whether the performance gap is purely from training recipe, not architecture.

GPU=0

# Config A: Full xPatch recipe (lr=0.0001, batch=2048, sigmoid, ep100, pat10, MSE)
echo "========== Config A: Full xPatch recipe =========="
for pred_len in 96 192 336 720; do
    echo "=== ETTh1 pred=${pred_len} v46_recipeA ==="
    python -u run.py \
        --is_training 1 \
        --root_path ./data/ \
        --data_path ETTh1.csv \
        --model_id ETTh1_336_${pred_len}_v46_recipeA \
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
        --lradj sigmoid \
        --loss MSE \
        --use_amp \
        --des "v46_recipeA_full_xpatch" \
        --gpu ${GPU}
done

# Config B: Just lower LR (everything else same as ours)
echo "========== Config B: Low LR only =========="
for pred_len in 96 192 336 720; do
    echo "=== ETTh1 pred=${pred_len} v46_recipeB ==="
    python -u run.py \
        --is_training 1 \
        --root_path ./data/ \
        --data_path ETTh1.csv \
        --model_id ETTh1_336_${pred_len}_v46_recipeB \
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
        --batch_size 32 \
        --learning_rate 0.0001 \
        --train_epochs 15 \
        --patience 3 \
        --lradj cosine \
        --loss ATAN_MAE \
        --use_amp \
        --des "v46_recipeB_low_lr" \
        --gpu ${GPU}
done

# Config C: Low LR + sigmoid + more epochs (but keep small batch + ATAN_MAE)
echo "========== Config C: Low LR + sigmoid + ep50 =========="
for pred_len in 96 192 336 720; do
    echo "=== ETTh1 pred=${pred_len} v46_recipeC ==="
    python -u run.py \
        --is_training 1 \
        --root_path ./data/ \
        --data_path ETTh1.csv \
        --model_id ETTh1_336_${pred_len}_v46_recipeC \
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
        --batch_size 32 \
        --learning_rate 0.0001 \
        --train_epochs 50 \
        --patience 10 \
        --lradj sigmoid \
        --loss ATAN_MAE \
        --use_amp \
        --des "v46_recipeC_lr_sigmoid_ep50" \
        --gpu ${GPU}
done

echo "=== TRAINING RECIPE RESULTS ==="
echo "v46 original:     96=0.367, 192=0.404, 336=0.429, 720=0.435"
echo "xPatch target:    96=0.355, 192=0.381, 336=0.398, 720=0.446"
echo "Config A = full xPatch recipe"
echo "Config B = just lower LR (0.0001 vs 0.001)"
echo "Config C = lower LR + sigmoid schedule + 50 epochs"
