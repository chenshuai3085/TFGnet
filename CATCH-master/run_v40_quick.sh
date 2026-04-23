#!/bin/bash
# Quick test: v40 (EMA + Codebook-PatchMixer + Frequency)
# Compare with v33c baseline on ETTh1

GPU=0
MODEL=TFGNet_v40
EPOCHS=15

# ---- v40 + ATAN_MAE (seq336) ----
echo "=== v40 ATAN_MAE seq336 ==="
NAME=v40_s336_atan
for PRED in 96 192 336 720; do
  echo "=== ETTh1 pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 16 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --gpu ${GPU}
done

# ---- v40 + AdamW + ATAN_MAE (seq336) ----
echo "=== v40 AdamW ATAN_MAE seq336 ==="
NAME=v40_s336_atan_adamw
for PRED in 96 720; do
  echo "=== ETTh1 pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 16 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --weight_decay 0.01 --gpu ${GPU}
done

echo "=== v40 Results ==="
echo "--- v40 s336 ATAN ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v40_s336_atan" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  v40_s336_atan-${pred}: ${result}"
done
echo "--- v40 s336 ATAN AdamW ---"
for pred in 96 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v40_s336_atan_adamw" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  v40_s336_atan_adamw-${pred}: ${result}"
done

echo "--- v33c s336 ATAN (baseline for comparison) ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v33c_s336_atan" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  v33c_s336_atan-${pred}: ${result}"
done
