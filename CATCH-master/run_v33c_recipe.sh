#!/bin/bash
# Test improved training recipes on v33c
# Hypothesis: training recipe (AdamW, sigmoid LR, more epochs) matters more than architecture

GPU=0
MODEL=TFGNet_v33c

# ---- Recipe 1: AdamW + cosine LR + 15 epochs (compare to baseline) ----
echo "=== Recipe 1: AdamW wd=0.01 ==="
NAME=v33c_adamw
for PRED in 96 720; do
  echo "=== ETTh1 pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 16 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs 15 --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --weight_decay 0.01 --gpu ${GPU}
done

# ---- Recipe 2: AdamW + sigmoid LR + 30 epochs ----
echo "=== Recipe 2: AdamW + sigmoid LR + 30ep ==="
NAME=v33c_adamw_sig30
for PRED in 96 720; do
  echo "=== ETTh1 pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 16 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs 30 --patience 5 --batch_size 32 --learning_rate 0.001 --lradj sigmoid \
    --loss ATAN_MAE --weight_decay 0.01 --gpu ${GPU}
done

# ---- Recipe 3: same on ETTh2 to test non-periodic dataset ----
echo "=== Recipe 3: ETTh2 comparison ==="
NAME=v33c_s336_atan_h2
for PRED in 96 720; do
  echo "=== ETTh2 pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_336_${PRED}_${NAME} --model ${MODEL} --data ETTh2 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 16 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs 30 --patience 5 --batch_size 32 --learning_rate 0.001 --lradj sigmoid \
    --loss ATAN_MAE --weight_decay 0.01 --gpu ${GPU}
done

echo "=== Recipe Results ==="
for name in v33c_adamw v33c_adamw_sig30; do
  echo "--- ${name} ---"
  for pred in 96 720; do
    result=$(grep -A1 "ETTh1_336_${pred}_${name}" result_long_term_forecast.txt | grep "mse:" | tail -1)
    echo "  ETTh1-${pred}: ${result}"
  done
done
echo "--- ETTh2 sig30 ---"
for pred in 96 720; do
  result=$(grep -A1 "ETTh2_336_${pred}_v33c_s336_atan_h2" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  ETTh2-${pred}: ${result}"
done
echo "--- v33c_s336_atan baseline ---"
for pred in 96 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v33c_s336_atan" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  ETTh1-${pred}: ${result}"
done
