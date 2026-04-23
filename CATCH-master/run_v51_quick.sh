#!/bin/bash
# v51: Simplified v46 — no TGB, no 2x EIA multiplier
# Also test with AdamW + weight_decay=0.01

GPU=0
EPOCHS=15
MODEL=TFGNet_v51

# Test 1: v51 base (no TGB, no 2x)
NAME=v51_simple
for PRED in 96 192 336 720; do
  echo "=== ETTh1 pred=${PRED} v51 ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --gpu ${GPU}
done

# Test 2: v51 + weight decay
NAME=v51_wd
for PRED in 96 192 336 720; do
  echo "=== ETTh1 pred=${PRED} v51+wd ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --use_adamw --weight_decay 0.01 --gpu ${GPU}
done

echo "=== RESULTS ==="
echo "--- v51 base ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v51_simple" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done
echo "--- v51 + weight_decay=0.01 ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v51_wd" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done
echo "--- v46 baseline ---"
echo "  96=0.361, 192=0.402, 336=0.425, 720=0.436"
