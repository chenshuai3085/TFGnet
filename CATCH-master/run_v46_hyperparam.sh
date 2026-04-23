#!/bin/bash
# Hyperparameter sweep on v46 base architecture
# Testing: MSE loss, lower LR, higher dropout, weight decay

GPU=0
MODEL=TFGNet_v46
EPOCHS=15

# --- Test 1: MSE loss (instead of ATAN_MAE) ---
echo "========== v46 MSE loss =========="
NAME=v46_mseloss
for PRED in 96 192 336 720; do
  echo "=== ETTh1 pred=${PRED} v46 MSE ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss MSE --gpu ${GPU}
done

# --- Test 2: Lower learning rate ---
echo "========== v46 lr=0.0005 =========="
NAME=v46_lr5e4
for PRED in 96 192 336 720; do
  echo "=== ETTh1 pred=${PRED} v46 lr=0.0005 ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.0005 --lradj cosine \
    --loss ATAN_MAE --gpu ${GPU}
done

# --- Test 3: Weight decay ---
echo "========== v46 weight_decay=1e-3 =========="
NAME=v46_wd1e3
for PRED in 96 192 336 720; do
  echo "=== ETTh1 pred=${PRED} v46 wd=1e-3 ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --gpu ${GPU} --use_adamw --weight_decay 0.001
done

echo "=== FINAL HYPERPARAM SUMMARY ==="
for exp in v46_mseloss v46_lr5e4 v46_wd1e3; do
  echo "--- ${exp} ---"
  for pred in 96 192 336 720; do
    result=$(grep -A1 "ETTh1_336_${pred}_${exp}" result_long_term_forecast.txt | grep "mse:" | tail -1)
    echo "  pred=${pred}: ${result}"
  done
done
echo "--- v46 baseline (ATAN_MAE, lr=0.001) ---"
echo "  96=0.361, 192=0.402, 336=0.425, 720=0.436"
echo "--- xPatch target ---"
echo "  96=0.355, 192=0.381, 336=0.398, 720=0.446"
