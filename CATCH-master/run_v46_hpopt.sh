#!/bin/bash
# Hyperparameter optimization for v46 patch24 (current best architecture)
# Test: longer training, larger model, different LR

GPU=0
MODEL=TFGNet_v46

# Test 1: Default v46_patch24 with longer training (epochs=30, patience=5)
echo "=== Test 1: v46_p24 long train ==="
NAME=v46_p24_long
for PRED in 96 192 336 720; do
  echo "=== ETTh1 pred=${PRED} long ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs 30 --patience 5 --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --gpu ${GPU}
done

# Test 2: Larger model (d_model=128, d_ff=512)
echo "=== Test 2: v46_p24 d128 ==="
NAME=v46_p24_d128
for PRED in 96 192 336 720; do
  echo "=== ETTh1 pred=${PRED} d128 ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 128 --n_heads 24 --d_ff 512 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs 20 --patience 5 --batch_size 32 --learning_rate 0.0005 --lradj cosine \
    --loss ATAN_MAE --gpu ${GPU}
done

# Test 3: Lower LR (0.0005) with standard size
echo "=== Test 3: v46_p24 lr5e4 ==="
NAME=v46_p24_lr5e4
for PRED in 96 192 336 720; do
  echo "=== ETTh1 pred=${PRED} lr5e4 ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs 30 --patience 5 --batch_size 32 --learning_rate 0.0005 --lradj cosine \
    --loss ATAN_MAE --gpu ${GPU}
done

echo "=== RESULTS ==="
echo "--- Test 1: Long training ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v46_p24_long" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done
echo "--- Test 2: d_model=128 ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v46_p24_d128" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done
echo "--- Test 3: lr=0.0005 ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v46_p24_lr5e4" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done
echo "--- v46 patch24 baseline ---"
echo "  ETTh1: 96=0.361, 192=0.402, 336=0.425, 720=0.436"
echo "--- xPatch targets ---"
echo "  ETTh1: 96=0.355, 192=0.381, 336=0.398, 720=0.446"
