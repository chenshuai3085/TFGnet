#!/bin/bash
# v26 multi-dataset sweep: ETTh1/h2 (L=96), ETTm1/m2 (L=336), pred_len=96
# Compare with published baselines to assess competitiveness

GPU=0
MODEL=TFGNet_v26
NAME=v26
EPOCHS=10

# ETTh1 - L=96, ps=24 (our best config)
echo "=== ETTh1 L=96 pred=96 ==="
python -u run.py \
  --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
  --model_id ETTh1_96_96_${NAME}_sweep --model ${MODEL} --data ETTh1 \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}_sweep" \
  --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.005 --lradj type1 \
  --gpu ${GPU}

# ETTh2 - L=96, ps=24
echo "=== ETTh2 L=96 pred=96 ==="
python -u run.py \
  --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
  --model_id ETTh2_96_96_${NAME}_sweep --model ${MODEL} --data ETTh2 \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}_sweep" \
  --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.005 --lradj type1 \
  --gpu ${GPU}

# ETTm1 - L=336, ps=24 (fair comparison with published)
echo "=== ETTm1 L=336 pred=96 ==="
python -u run.py \
  --is_training 1 --root_path ./data/ --data_path ETTm1.csv \
  --model_id ETTm1_336_96_${NAME}_sweep --model ${MODEL} --data ETTm1 \
  --features M --seq_len 336 --label_len 48 --pred_len 96 \
  --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 32 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}_sweep" \
  --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.005 --lradj type1 \
  --gpu ${GPU}

# ETTm2 - L=336, ps=24
echo "=== ETTm2 L=336 pred=96 ==="
python -u run.py \
  --is_training 1 --root_path ./data/ --data_path ETTm2.csv \
  --model_id ETTm2_336_96_${NAME}_sweep --model ${MODEL} --data ETTm2 \
  --features M --seq_len 336 --label_len 48 --pred_len 96 \
  --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 32 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}_sweep" \
  --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.005 --lradj type1 \
  --gpu ${GPU}

echo "=== v26 sweep complete ==="
echo "Results:"
for id in ETTh1_96_96 ETTh2_96_96 ETTm1_336_96 ETTm2_336_96; do
  result=$(grep -A1 "${id}_${NAME}_sweep" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  ${id}: ${result}"
done
