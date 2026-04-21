#!/bin/bash
# Quick test: v36 (PatchAttention + FreqExtrap) on ETTh1
# Compare v36 at seq_len=96 vs v33c at seq_len=96 to isolate attention effect
# Then v36 at seq_len=336 to test with longer lookback

GPU=0
MODEL=TFGNet_v36
EPOCHS=15

# ---- Phase 1: seq_len=96 (same as v33c) ----
echo "=== Phase 1: v36 seq96 ==="
NAME=v36_s96
for PRED in 96 720; do
  echo "=== ETTh1 L=96 pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_96_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 96 --label_len 48 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --gpu ${GPU}
done

echo "=== v36 seq96 results ==="
for pred in 96 720; do
  result=$(grep -A1 "ETTh1_96_${pred}_${NAME}" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  ETTh1-${pred}: ${result}"
done

# ---- Phase 2: seq_len=336 ----
echo "=== Phase 2: v36 seq336 ==="
NAME=v36_s336
for PRED in 96 192 336 720; do
  echo "=== ETTh1 L=336 pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 16 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --gpu ${GPU}
done

echo "=== v36 results ==="
echo "Phase 1 (seq96):"
NAME=v36_s96
for pred in 96 720; do
  result=$(grep -A1 "ETTh1_96_${pred}_${NAME}" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  ETTh1-${pred}: ${result}"
done
echo "Phase 2 (seq336):"
NAME=v36_s336
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_${NAME}" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  ETTh1-${pred}: ${result}"
done
