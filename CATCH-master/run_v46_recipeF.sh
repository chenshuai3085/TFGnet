#!/bin/bash
# Config F: Optimized recipe for v46 specifically
# Key insight: batch=2048 gives too few gradient steps for our small model.
# Instead: keep batch=32, reduce lr to 0.0005, extend training to 30 epochs.

GPU=0

echo "========== Config F: Tuned recipe (lr=0.0005, ep30, pat5, cosine) =========="
for pred_len in 96 192 336 720; do
    echo "=== ETTh1 pred=${pred_len} v46_recipeF ==="
    python -u run.py \
        --is_training 1 \
        --root_path ./data/ \
        --data_path ETTh1.csv \
        --model_id ETTh1_336_${pred_len}_v46_recipeF \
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
        --learning_rate 0.0005 \
        --train_epochs 30 \
        --patience 5 \
        --lradj cosine \
        --loss ATAN_MAE \
        --use_amp \
        --des "v46_recipeF_lr5e4_ep30" \
        --gpu ${GPU}
done

# Config G: Even lower lr with longer training
echo "========== Config G: Lower LR (lr=0.0003, ep50, pat7, cosine) =========="
for pred_len in 96 192 336 720; do
    echo "=== ETTh1 pred=${pred_len} v46_recipeG ==="
    python -u run.py \
        --is_training 1 \
        --root_path ./data/ \
        --data_path ETTh1.csv \
        --model_id ETTh1_336_${pred_len}_v46_recipeG \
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
        --learning_rate 0.0003 \
        --train_epochs 50 \
        --patience 7 \
        --lradj cosine \
        --loss ATAN_MAE \
        --use_amp \
        --des "v46_recipeG_lr3e4_ep50" \
        --gpu ${GPU}
done

echo "=== CONFIG F/G RESULTS ==="
echo "v46 original (lr=0.001, ep15): 96=0.367, 192=0.404, 336=0.429, 720=0.435"
echo "xPatch target:                 96=0.355, 192=0.381, 336=0.398, 720=0.446"
echo "Config F = lr=0.0005, ep30, pat5, cosine, ATAN_MAE"
echo "Config G = lr=0.0003, ep50, pat7, cosine, ATAN_MAE"
