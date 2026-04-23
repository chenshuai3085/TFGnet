#!/bin/bash
# Full benchmark: v46 with best recipe across all 6 datasets
# ETTh1, ETTh2, ETTm1, ETTm2, Weather, Traffic

GPU=0
MODEL=TFGNet_v46

# Best recipe from Config F analysis: original recipe is already optimal
# lr=0.001, ep15, pat3, cosine, ATAN_MAE, batch=32
LR=0.001
EPOCHS=15
PATIENCE=3
LRADJ=cosine
LOSS=ATAN_MAE

echo "========== Full Benchmark: ${MODEL} =========="
echo "Recipe: lr=${LR}, ep=${EPOCHS}, pat=${PATIENCE}, ${LRADJ}, ${LOSS}"
echo "Start: $(date)"

# --- ETTh1 ---
echo "=== Dataset: ETTh1 ==="
for pred_len in 96 192 336 720; do
    echo "--- ETTh1 pred=${pred_len} ---"
    python -u run.py \
        --is_training 1 \
        --root_path ./data/ \
        --data_path ETTh1.csv \
        --model_id ETTh1_336_${pred_len}_benchmark \
        --model ${MODEL} \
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
        --learning_rate ${LR} \
        --train_epochs ${EPOCHS} \
        --patience ${PATIENCE} \
        --lradj ${LRADJ} \
        --loss ${LOSS} \
        --use_amp \
        --des "benchmark" \
        --gpu ${GPU}
done

# --- ETTh2 ---
echo "=== Dataset: ETTh2 ==="
for pred_len in 96 192 336 720; do
    echo "--- ETTh2 pred=${pred_len} ---"
    python -u run.py \
        --is_training 1 \
        --root_path ./data/ \
        --data_path ETTh2.csv \
        --model_id ETTh2_336_${pred_len}_benchmark \
        --model ${MODEL} \
        --data ETTh2 \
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
        --learning_rate ${LR} \
        --train_epochs ${EPOCHS} \
        --patience ${PATIENCE} \
        --lradj ${LRADJ} \
        --loss ${LOSS} \
        --use_amp \
        --des "benchmark" \
        --gpu ${GPU}
done

# --- ETTm1 ---
echo "=== Dataset: ETTm1 ==="
for pred_len in 96 192 336 720; do
    echo "--- ETTm1 pred=${pred_len} ---"
    python -u run.py \
        --is_training 1 \
        --root_path ./data/ \
        --data_path ETTm1.csv \
        --model_id ETTm1_336_${pred_len}_benchmark \
        --model ${MODEL} \
        --data ETTm1 \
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
        --learning_rate ${LR} \
        --train_epochs ${EPOCHS} \
        --patience ${PATIENCE} \
        --lradj ${LRADJ} \
        --loss ${LOSS} \
        --use_amp \
        --des "benchmark" \
        --gpu ${GPU}
done

# --- ETTm2 ---
echo "=== Dataset: ETTm2 ==="
for pred_len in 96 192 336 720; do
    echo "--- ETTm2 pred=${pred_len} ---"
    python -u run.py \
        --is_training 1 \
        --root_path ./data/ \
        --data_path ETTm2.csv \
        --model_id ETTm2_336_${pred_len}_benchmark \
        --model ${MODEL} \
        --data ETTm2 \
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
        --learning_rate ${LR} \
        --train_epochs ${EPOCHS} \
        --patience ${PATIENCE} \
        --lradj ${LRADJ} \
        --loss ${LOSS} \
        --use_amp \
        --des "benchmark" \
        --gpu ${GPU}
done

# --- Weather ---
echo "=== Dataset: Weather ==="
for pred_len in 96 192 336 720; do
    echo "--- Weather pred=${pred_len} ---"
    python -u run.py \
        --is_training 1 \
        --root_path /home/chenshuai/Project/lxy/dataset/weather/ \
        --data_path weather.csv \
        --model_id Weather_336_${pred_len}_benchmark \
        --model ${MODEL} \
        --data custom \
        --features M \
        --seq_len 336 \
        --label_len 168 \
        --pred_len ${pred_len} \
        --e_layers 2 \
        --d_model 64 \
        --d_ff 256 \
        --n_heads 24 \
        --dropout 0.1 \
        --enc_in 21 \
        --dec_in 21 \
        --c_out 21 \
        --batch_size 32 \
        --learning_rate ${LR} \
        --train_epochs ${EPOCHS} \
        --patience ${PATIENCE} \
        --lradj ${LRADJ} \
        --loss ${LOSS} \
        --use_amp \
        --des "benchmark" \
        --gpu ${GPU}
done

# --- Traffic ---
echo "=== Dataset: Traffic ==="
for pred_len in 96 192 336 720; do
    echo "--- Traffic pred=${pred_len} ---"
    python -u run.py \
        --is_training 1 \
        --root_path /home/chenshuai/Project/lxy/dataset/traffic/ \
        --data_path traffic.csv \
        --model_id Traffic_336_${pred_len}_benchmark \
        --model ${MODEL} \
        --data custom \
        --features M \
        --seq_len 336 \
        --label_len 168 \
        --pred_len ${pred_len} \
        --e_layers 2 \
        --d_model 64 \
        --d_ff 256 \
        --n_heads 24 \
        --dropout 0.1 \
        --enc_in 862 \
        --dec_in 862 \
        --c_out 862 \
        --batch_size 8 \
        --learning_rate ${LR} \
        --train_epochs ${EPOCHS} \
        --patience ${PATIENCE} \
        --lradj ${LRADJ} \
        --loss ${LOSS} \
        --use_amp \
        --des "benchmark" \
        --gpu ${GPU}
done

echo "========== FULL BENCHMARK COMPLETE =========="
echo "End: $(date)"
