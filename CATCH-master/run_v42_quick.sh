#!/bin/bash
# Quick test: v42 Attention-PatchMixer + FreqDisentangler + Adaptive Fusion
# Test on ETTh1 (4 horizons) + ETTh2 (2 horizons)
# Also test capacity sweep: d_model=64 vs d_model=128

GPU=0
EPOCHS=15

# ---- v42 default (d_model=64) on ETTh1 ----
echo "=== v42 d64 ETTh1 ==="
MODEL=TFGNet_v42
NAME=v42_d64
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

# ---- v42 d_model=128 on ETTh1 (capacity test) ----
echo "=== v42 d128 ETTh1 ==="
NAME=v42_d128
for PRED in 96 192 336 720; do
  echo "=== ETTh1 pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 128 --n_heads 16 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --gpu ${GPU}
done

# ---- v42 on ETTh2 (non-periodic, biggest gap) ----
echo "=== v42 ETTh2 ==="
NAME=v42_d64
for PRED in 96 720; do
  echo "=== ETTh2 pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_336_${PRED}_${NAME} --model ${MODEL} --data ETTh2 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 16 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --gpu ${GPU}
done

# ---- v33c d_model=128 (capacity baseline) ----
echo "=== v33c d128 ETTh1 ==="
MODEL=TFGNet_v33c
NAME=v33c_d128
for PRED in 96 192 336 720; do
  echo "=== ETTh1 pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 128 --n_heads 16 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --gpu ${GPU}
done

echo "=== RESULTS ==="
echo "--- v42 d64 ETTh1 ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v42_d64" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done
echo "--- v42 d128 ETTh1 ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v42_d128" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done
echo "--- v42 d64 ETTh2 ---"
for pred in 96 720; do
  result=$(grep -A1 "ETTh2_336_${pred}_v42_d64" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done
echo "--- v33c d128 ETTh1 ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v33c_d128" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done
echo "--- Baselines ---"
echo "  v33c d64: 96=0.369, 192=0.412, 336=0.442, 720=0.452"
echo "  v39 d64:  96=0.377, 192=0.419, 336=0.434, 720=0.440"
echo "  xPatch:   96=0.355, 192=0.381, 336=0.398, 720=0.446"
echo "  interPDN: 96=0.338, 192=0.362, 336=0.378, 720=0.432"
