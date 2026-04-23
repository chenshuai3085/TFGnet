#!/bin/bash
# Quick test: v43 (Multi-Scale PatchMLP) and v44 (v33c + Temporal Gradient)
# Test on ETTh1 (4 horizons) + ETTh2 (2 horizons each)

GPU=0
EPOCHS=15

# ---- v44 (v33c + TGB) on ETTh1 ----
echo "=== v44 ETTh1 ==="
MODEL=TFGNet_v44
NAME=v44_s336_atan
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

# ---- v44 on ETTh2 ----
echo "=== v44 ETTh2 ==="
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

# ---- v43 (Multi-Scale) on ETTh1 ----
echo "=== v43 ETTh1 ==="
MODEL=TFGNet_v43
NAME=v43_s336_atan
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

# ---- v43 on ETTh2 ----
echo "=== v43 ETTh2 ==="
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

echo "=== RESULTS ==="
echo "--- v44 (v33c + TGB) ETTh1 ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v44_s336_atan" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done
echo "--- v44 ETTh2 ---"
for pred in 96 720; do
  result=$(grep -A1 "ETTh2_336_${pred}_v44_s336_atan" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done
echo "--- v43 (Multi-Scale) ETTh1 ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v43_s336_atan" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done
echo "--- v43 ETTh2 ---"
for pred in 96 720; do
  result=$(grep -A1 "ETTh2_336_${pred}_v43_s336_atan" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done
echo "--- v33c baseline ---"
echo "  ETTh1: 96=0.369, 192=0.412, 336=0.442, 720=0.452"
echo "  ETTh2: 96=0.282, 720=0.394"
echo "--- xPatch targets ---"
echo "  ETTh1: 96=0.355, 192=0.381, 336=0.398, 720=0.446"
echo "--- GFMixer targets ---"
echo "  ETTh1: 96=0.353, 192=0.391, 336=0.402, 720=0.446"
