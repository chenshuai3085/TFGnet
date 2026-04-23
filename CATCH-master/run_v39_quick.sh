#!/bin/bash
# Quick test: v39 (Frequency Disentanglement + PatchMixer)
# Test with ATAN_MAE on ETTh1 at all horizons

GPU=0
MODEL=TFGNet_v39
EPOCHS=15

# ---- v39 + ATAN_MAE (seq96) ----
echo "=== v39 ATAN_MAE seq96 ==="
NAME=v39_atan
for PRED in 96 192 336 720; do
  echo "=== ETTh1 pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_96_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 96 --label_len 48 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --gpu ${GPU}
done

# ---- v39 + ATAN_MAE (seq336) ----
echo "=== v39 ATAN_MAE seq336 ==="
NAME=v39_s336_atan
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

# ---- v39 MSE (seq96, for direct v33c comparison) ----
echo "=== v39 MSE seq96 ==="
NAME=v39_mse
for PRED in 96 720; do
  echo "=== ETTh1 pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_96_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 96 --label_len 48 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss MSE --gpu ${GPU}
done

echo "=== v39 Results ==="
echo "--- seq96 ATAN ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_96_${pred}_v39_atan" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  v39_atan-${pred}: ${result}"
done
echo "--- seq336 ATAN ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v39_s336_atan" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  v39_s336_atan-${pred}: ${result}"
done
echo "--- seq96 MSE ---"
for pred in 96 720; do
  result=$(grep -A1 "ETTh1_96_${pred}_v39_mse" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  v39_mse-${pred}: ${result}"
done
