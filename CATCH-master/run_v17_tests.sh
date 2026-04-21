#!/bin/bash
# Test v17 (Spectral Prototype) and v17b (Prototype MoE) on ETTh1-96

GPU=0

echo "=== v17 (Spectral Prototype + DLinear) ETTh1-96 ==="
python -u run.py \
  --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
  --model_id ETTh1_96_96_v17 --model TFGNet_v17 --data ETTh1 \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 64 --n_heads 8 --d_ff 256 --moving_avg 49 --des 'v17_initial' \
  --itr 1 --train_epochs 20 --batch_size 32 --learning_rate 0.005 --lradj type1 \
  --gpu ${GPU}

echo "=== v17b (Prototype MoE DLinear) ETTh1-96 ==="
python -u run.py \
  --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
  --model_id ETTh1_96_96_v17b --model TFGNet_v17b --data ETTh1 \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 64 --n_heads 8 --d_ff 256 --moving_avg 49 --des 'v17b_initial' \
  --itr 1 --train_epochs 20 --batch_size 32 --learning_rate 0.005 --lradj type1 \
  --gpu ${GPU}

# Also test v17b with fewer experts (4 instead of 8) to reduce overfitting risk
echo "=== v17b (4 experts) ETTh1-96 ==="
python -u run.py \
  --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
  --model_id ETTh1_96_96_v17b_k4 --model TFGNet_v17b --data ETTh1 \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 64 --n_heads 4 --d_ff 256 --moving_avg 49 --des 'v17b_k4' \
  --itr 1 --train_epochs 20 --batch_size 32 --learning_rate 0.005 --lradj type1 \
  --gpu ${GPU}

echo "=== v18 (Freq-Filtered DLinear) ETTh1-96 ==="
python -u run.py \
  --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
  --model_id ETTh1_96_96_v18 --model TFGNet_v18 --data ETTh1 \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 64 --n_heads 4 --d_ff 256 --moving_avg 49 --des 'v18_initial' \
  --itr 1 --train_epochs 20 --batch_size 32 --learning_rate 0.005 --lradj type1 \
  --gpu ${GPU}

echo "=== v18b (Freq-Filter + SpectralResidual) ETTh1-96 ==="
python -u run.py \
  --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
  --model_id ETTh1_96_96_v18b --model TFGNet_v18b --data ETTh1 \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 64 --n_heads 4 --d_ff 256 --moving_avg 49 --des 'v18b_initial' \
  --itr 1 --train_epochs 20 --batch_size 32 --learning_rate 0.005 --lradj type1 \
  --gpu ${GPU}

echo "=== v19 (Dual-Branch Adaptive Fusion) ETTh1-96 ==="
python -u run.py \
  --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
  --model_id ETTh1_96_96_v19 --model TFGNet_v19 --data ETTh1 \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 64 --n_heads 4 --d_ff 256 --moving_avg 49 --des 'v19_initial' \
  --itr 1 --train_epochs 20 --batch_size 32 --learning_rate 0.005 --lradj type1 \
  --gpu ${GPU}

echo "=== v20 (Spectral FiLM-DLinear) ETTh1-96 ==="
python -u run.py \
  --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
  --model_id ETTh1_96_96_v20 --model TFGNet_v20 --data ETTh1 \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 64 --n_heads 4 --d_ff 256 --moving_avg 49 --des 'v20_initial' \
  --itr 1 --train_epochs 20 --batch_size 32 --learning_rate 0.005 --lradj type1 \
  --gpu ${GPU}

echo "=== v20b (CtxFilter + FiLM) ETTh1-96 ==="
python -u run.py \
  --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
  --model_id ETTh1_96_96_v20b --model TFGNet_v20b --data ETTh1 \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 64 --n_heads 4 --d_ff 256 --moving_avg 49 --des 'v20b_initial' \
  --itr 1 --train_epochs 20 --batch_size 32 --learning_rate 0.005 --lradj type1 \
  --gpu ${GPU}

echo "=== All new model tests complete ==="
