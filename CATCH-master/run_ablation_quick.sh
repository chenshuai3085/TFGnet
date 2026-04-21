#!/bin/bash
# Quick ablation: test 4 factors on ETTh1-{96,720}
# Factor 1: ATAN_MAE loss (v33c + ATAN_MAE)
# Factor 2: Longer lookback (v33c + seq_len=336)
# Factor 3: Attention mixer (v36 + seq_len=96)
# Factor 4: EMA+CNN architecture (v37 + MSE)
# Baseline: v33c at seq96 + MSE (already done: 96=0.3717, 720=0.4967)

GPU=0
EPOCHS=15

# ---- Factor 1: ATAN_MAE loss on v33c ----
NAME=v33c_atan
for PRED in 96 720; do
  echo "=== F1: v33c ATAN_MAE pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_96_${PRED}_${NAME} --model TFGNet_v33c --data ETTh1 \
    --features M --seq_len 96 --label_len 48 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --gpu ${GPU}
done

# ---- Factor 2: seq_len=336 on v33c ----
NAME=v33c_s336
for PRED in 96 720; do
  echo "=== F2: v33c seq336 pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${PRED}_${NAME} --model TFGNet_v33c --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 16 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --gpu ${GPU}
done

# ---- Factor 3: Attention mixer (v36 at seq96) ----
NAME=v36_s96
for PRED in 96 720; do
  echo "=== F3: v36 seq96 pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_96_${PRED}_${NAME} --model TFGNet_v36 --data ETTh1 \
    --features M --seq_len 96 --label_len 48 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --gpu ${GPU}
done

# ---- Factor 4: EMA+CNN (v37 at seq96) ----
NAME=v37_mse
for PRED in 96 720; do
  echo "=== F4: v37 MSE pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_96_${PRED}_${NAME} --model TFGNet_v37 --data ETTh1 \
    --features M --seq_len 96 --label_len 48 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --gpu ${GPU}
done

echo "=== Quick Ablation Results ==="
echo "Baseline v33c: 96=0.3717, 720=0.4967"
echo ""
for name in v33c_atan v33c_s336 v36_s96 v37_mse; do
  for pred in 96 720; do
    if [ "${name}" = "v33c_s336" ]; then
      result=$(grep -A1 "ETTh1_336_${pred}_${name}" result_long_term_forecast.txt | grep "mse:" | tail -1)
    else
      result=$(grep -A1 "ETTh1_96_${pred}_${name}" result_long_term_forecast.txt | grep "mse:" | tail -1)
    fi
    echo "  ${name}-${pred}: ${result}"
  done
done
