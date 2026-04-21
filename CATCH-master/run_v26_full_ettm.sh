#!/bin/bash
# v26 full benchmark: ETTm1/m2 × pred_len={96,192,336,720}

GPU=0
MODEL=TFGNet_v26
NAME=v26_full
EPOCHS=10

# ETTm1 - all pred_lens
for PRED in 96 192 336 720; do
  echo "=== ETTm1 L=96 pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTm1.csv \
    --model_id ETTm1_96_${PRED}_${NAME} --model ${MODEL} --data ETTm1 \
    --features M --seq_len 96 --label_len 48 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.005 --lradj type1 \
    --gpu ${GPU}
done

# ETTm2 - all pred_lens
for PRED in 96 192 336 720; do
  echo "=== ETTm2 L=96 pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTm2.csv \
    --model_id ETTm2_96_${PRED}_${NAME} --model ${MODEL} --data ETTm2 \
    --features M --seq_len 96 --label_len 48 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.005 --lradj type1 \
    --gpu ${GPU}
done

echo "=== ETTm full benchmark complete ==="
echo "Results:"
for ds in ETTm1 ETTm2; do
  for pred in 96 192 336 720; do
    result=$(grep -A1 "${ds}_96_${pred}_${NAME}" result_long_term_forecast.txt | grep "mse:" | tail -1)
    echo "  ${ds}-${pred}: ${result}"
  done
done
