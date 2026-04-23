#!/bin/bash
# Quick test: v47 (v46 + Global Cycle Retriever + Period-Aligned Patch24 + Freq Loss)
# Test on ETTh1 (4 horizons) + ETTh2 (2 horizons)

GPU=0
EPOCHS=15

echo "=== v47 ETTh1 ==="
MODEL=TFGNet_v47
NAME=v47_gcr_atan
for PRED in 96 192 336 720; do
  echo "=== ETTh1 pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --gpu ${GPU}
done

echo "=== v47 ETTh2 ==="
for PRED in 96 720; do
  echo "=== ETTh2 pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_336_${PRED}_${NAME} --model ${MODEL} --data ETTh2 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --gpu ${GPU}
done

echo "=== RESULTS ==="
echo "--- v47 (GCR+Patch24+FreqLoss) ETTh1 ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v47_gcr_atan" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done
echo "--- v47 ETTh2 ---"
for pred in 96 720; do
  result=$(grep -A1 "ETTh2_336_${pred}_v47_gcr_atan" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done
echo "--- v46 patch24 (current best) ---"
echo "  ETTh1: 96=0.361, 192=0.402, 336=0.425, 720=0.436"
echo "  ETTh2: 96=0.279, 720=0.390"
echo "--- xPatch targets ---"
echo "  ETTh1: 96=0.355, 192=0.381, 336=0.398, 720=0.446"
