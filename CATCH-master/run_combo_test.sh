#!/bin/bash
# Test winning combinations from ablation
# Combo 1: v33c + seq336 + ATAN_MAE (both F1+F2 winners combined)
# Combo 2: v38 + seq336 + ATAN_MAE (best architecture + best training)

GPU=0
EPOCHS=15

# ---- Combo 1: v33c + seq336 + ATAN_MAE ----
echo "=== Combo 1: v33c + seq336 + ATAN_MAE ==="
NAME=v33c_s336_atan
for PRED in 96 192 336 720; do
  echo "=== ETTh1 pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${PRED}_${NAME} --model TFGNet_v33c --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 16 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --gpu ${GPU}
done

# ---- Combo 2: v38 + seq336 + ATAN_MAE + AdamW ----
echo "=== Combo 2: v38 + seq336 + ATAN_MAE + AdamW ==="
NAME=v38_s336_atan_adamw
for PRED in 96 192 336 720; do
  echo "=== ETTh1 pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${PRED}_${NAME} --model TFGNet_v38 --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 3 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 16 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --weight_decay 0.01 --gpu ${GPU}
done

echo "=== Combo Results ==="
for name in v33c_s336_atan v38_s336_atan_adamw; do
  for pred in 96 192 336 720; do
    result=$(grep -A1 "ETTh1_336_${pred}_${name}" result_long_term_forecast.txt | grep "mse:" | tail -1)
    echo "  ${name}-${pred}: ${result}"
  done
done
