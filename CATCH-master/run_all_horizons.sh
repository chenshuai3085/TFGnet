#!/bin/bash
# Run v8c on all horizons for all datasets
# ETTh datasets: sl=96, d_model=64
# ETTm datasets: sl=336, d_model=32

GPU=0

for pred_len in 96 192 336 720; do
  echo "=== ETTh1 pred_len=${pred_len} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_96_${pred_len}_v8c --model TFGNet_v8c --data ETTh1 \
    --features M --seq_len 96 --label_len 48 --pred_len ${pred_len} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 4 --d_ff 256 --moving_avg 49 --des 'v8c_final' \
    --itr 1 --train_epochs 20 --batch_size 32 --learning_rate 0.005 --lradj type1 \
    --gpu ${GPU}

  echo "=== ETTh2 pred_len=${pred_len} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_96_${pred_len}_v8c --model TFGNet_v8c --data ETTh2 \
    --features M --seq_len 96 --label_len 48 --pred_len ${pred_len} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 4 --d_ff 256 --moving_avg 49 --des 'v8c_final' \
    --itr 1 --train_epochs 20 --batch_size 32 --learning_rate 0.005 --lradj type1 \
    --gpu ${GPU}

  echo "=== ETTm1 pred_len=${pred_len} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTm1.csv \
    --model_id ETTm1_336_${pred_len}_v8c --model TFGNet_v8c --data ETTm1 \
    --features M --seq_len 336 --label_len 48 --pred_len ${pred_len} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 32 --n_heads 4 --d_ff 256 --moving_avg 49 --des 'v8c_final' \
    --itr 1 --train_epochs 20 --batch_size 32 --learning_rate 0.005 --lradj type1 \
    --gpu ${GPU}

  echo "=== ETTm2 pred_len=${pred_len} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTm2.csv \
    --model_id ETTm2_336_${pred_len}_v8c --model TFGNet_v8c --data ETTm2 \
    --features M --seq_len 336 --label_len 48 --pred_len ${pred_len} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 32 --n_heads 4 --d_ff 256 --moving_avg 49 --des 'v8c_final' \
    --itr 1 --train_epochs 20 --batch_size 32 --learning_rate 0.005 --lradj type1 \
    --gpu ${GPU}
done

echo "=== All experiments complete ==="
