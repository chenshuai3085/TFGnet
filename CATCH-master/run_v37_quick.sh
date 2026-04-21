#!/bin/bash
# Quick test: v37 (EMA + CNN/Linear + Freq) with ATAN_MAE loss
# Test on ETTh1 at pred_len=96 and 720 to check both short and long horizons

GPU=0
MODEL=TFGNet_v37
EPOCHS=15

# ---- v37 with MSE loss (baseline) ----
echo "=== v37 MSE loss ==="
NAME=v37_mse
for PRED in 96 720; do
  echo "=== ETTh1 pred=${PRED} MSE ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_96_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 96 --label_len 48 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss MSE --gpu ${GPU}
done

# ---- v37 with ATAN_MAE loss (xPatch-style) ----
echo "=== v37 ATAN_MAE loss ==="
NAME=v37_atan
for PRED in 96 720; do
  echo "=== ETTh1 pred=${PRED} ATAN_MAE ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_96_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 96 --label_len 48 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --gpu ${GPU}
done

# ---- v33c with ATAN_MAE loss (test loss on existing best model) ----
echo "=== v33c ATAN_MAE loss ==="
NAME=v33c_atan
MODEL2=TFGNet_v33c
for PRED in 96 720; do
  echo "=== ETTh1 pred=${PRED} v33c ATAN_MAE ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_96_${PRED}_${NAME} --model ${MODEL2} --data ETTh1 \
    --features M --seq_len 96 --label_len 48 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --gpu ${GPU}
done

echo "=== Results ==="
for name in v37_mse v37_atan v33c_atan; do
  for pred in 96 720; do
    result=$(grep -A1 "ETTh1_96_${pred}_${name}" result_long_term_forecast.txt | grep "mse:" | tail -1)
    echo "  ${name}-${pred}: ${result}"
  done
done
