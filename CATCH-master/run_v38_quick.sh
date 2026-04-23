#!/bin/bash
# Quick test: v38 (EMA + Overlapping PatchMixer + Freq)
# Test on ETTh1 at pred_len=96 and 720

GPU=0
MODEL=TFGNet_v38
EPOCHS=15

# ---- v38 with MSE loss (baseline comparison) ----
echo "=== v38 MSE loss ==="
NAME=v38_mse
for PRED in 96 720; do
  echo "=== ETTh1 pred=${PRED} MSE ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_96_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 96 --label_len 48 --pred_len ${PRED} \
    --e_layers 3 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss MSE --gpu ${GPU}
done

# ---- v38 with ATAN_MAE loss ----
echo "=== v38 ATAN_MAE loss ==="
NAME=v38_atan
for PRED in 96 720; do
  echo "=== ETTh1 pred=${PRED} ATAN_MAE ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_96_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 96 --label_len 48 --pred_len ${PRED} \
    --e_layers 3 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --gpu ${GPU}
done

# ---- v38 with ATAN_MAE + AdamW (full xPatch recipe) ----
echo "=== v38 ATAN_MAE + AdamW ==="
NAME=v38_atan_adamw
for PRED in 96 720; do
  echo "=== ETTh1 pred=${PRED} ATAN_MAE+AdamW ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_96_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 96 --label_len 48 --pred_len ${PRED} \
    --e_layers 3 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --weight_decay 0.01 --gpu ${GPU}
done

echo "=== v38 Results ==="
for name in v38_mse v38_atan v38_atan_adamw; do
  for pred in 96 720; do
    result=$(grep -A1 "ETTh1_96_${pred}_${name}" result_long_term_forecast.txt | grep "mse:" | tail -1)
    echo "  ${name}-${pred}: ${result}"
  done
done
