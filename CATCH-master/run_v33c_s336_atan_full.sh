#!/bin/bash
# Full benchmark: v33c + seq336 + ATAN_MAE
# All 4 ETT datasets × 4 horizons = 16 experiments
# (ETTh1 already done in combo_test, but re-run for consistency)

GPU=0
MODEL=TFGNet_v33c
EPOCHS=15
NAME=v33c_s336_atan

for DATA in ETTh1 ETTh2 ETTm1 ETTm2; do
  for PRED in 96 192 336 720; do
    echo "=== ${DATA} L=336 pred=${PRED} ==="
    python -u run.py \
      --is_training 1 --root_path ./data/ --data_path ${DATA}.csv \
      --model_id ${DATA}_336_${PRED}_${NAME} --model ${MODEL} --data ${DATA} \
      --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
      --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
      --d_model 64 --n_heads 16 --d_ff 256 --moving_avg 49 --des "${NAME}" \
      --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
      --loss ATAN_MAE --gpu ${GPU}
  done
done

echo "=== v33c Full Benchmark Results ==="
for DATA in ETTh1 ETTh2 ETTm1 ETTm2; do
  echo "${DATA}:"
  for pred in 96 192 336 720; do
    result=$(grep -A1 "${DATA}_336_${pred}_${NAME}" result_long_term_forecast.txt | grep "mse:" | tail -1)
    echo "  pred=${pred}: ${result}"
  done
done
