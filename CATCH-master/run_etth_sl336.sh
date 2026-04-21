#!/bin/bash
# Test best model on ETTh with seq_len=336 (matching published baselines)
# Published DLinear/PatchTST use L=336-512 for ETTh datasets
# Our previous ETTh experiments used L=96, which handicaps long-horizon prediction

GPU=0
MODEL=${1:-TFGNet_v8c}  # Allow passing model name as argument
NAME=${2:-v8c}

echo "Testing ${NAME} on ETTh datasets with seq_len=336"

for pred_len in 96 192 336 720; do
  echo "=== ETTh1 sl336 pred_len=${pred_len} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${pred_len}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 336 --label_len 48 --pred_len ${pred_len} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 4 --d_ff 256 --moving_avg 49 --des "${NAME}_sl336" \
    --itr 1 --train_epochs 20 --batch_size 32 --learning_rate 0.005 --lradj type1 \
    --gpu ${GPU}

  echo "=== ETTh2 sl336 pred_len=${pred_len} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_336_${pred_len}_${NAME} --model ${MODEL} --data ETTh2 \
    --features M --seq_len 336 --label_len 48 --pred_len ${pred_len} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 4 --d_ff 256 --moving_avg 49 --des "${NAME}_sl336" \
    --itr 1 --train_epochs 20 --batch_size 32 --learning_rate 0.005 --lradj type1 \
    --gpu ${GPU}
done

echo "=== ETTh sl336 sweep complete ==="
echo "Results:"
for ds in ETTh1 ETTh2; do
  for pl in 96 192 336 720; do
    result=$(grep -A1 "${ds}_336_${pl}_${NAME}.*${NAME}_sl336" result_long_term_forecast.txt | grep "mse:" | tail -1)
    echo "  ${ds}-${pl}: ${result}"
  done
done
