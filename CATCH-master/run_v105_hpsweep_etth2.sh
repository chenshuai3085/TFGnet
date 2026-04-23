#!/bin/bash
# Focused hyperparameter sweep for v105 on ETTh2 pred=96
# Test: seq_len=512, d_model=128, batch_size=64, MSE loss, dropout=0.05
GPU=0

# Test 1: seq_len=512 (21+ days lookback instead of 14)
echo "=== v105 ETTh2 seq512 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_512_96_v105_s512 --model TFGNet_v105 --data ETTh2 \
    --features M --seq_len 512 --label_len 256 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v105_s512" --gpu ${GPU}

# Test 2: d_model=128 (double capacity)
echo "=== v105 ETTh2 dm128 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_336_96_v105_dm128 --model TFGNet_v105 --data ETTh2 \
    --features M --seq_len 336 --label_len 168 --pred_len 96 \
    --e_layers 2 --d_model 128 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v105_dm128" --gpu ${GPU}

# Test 3: MSE loss instead of ATAN_MAE
echo "=== v105 ETTh2 MSEloss ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_336_96_v105_mse --model TFGNet_v105 --data ETTh2 \
    --features M --seq_len 336 --label_len 168 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss MSE --use_amp \
    --des "v105_mse" --gpu ${GPU}

# Test 4: Lower dropout
echo "=== v105 ETTh2 drop005 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_336_96_v105_d005 --model TFGNet_v105 --data ETTh2 \
    --features M --seq_len 336 --label_len 168 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.05 --batch_size 32 --learning_rate 0.001 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v105_d005" --gpu ${GPU}

# Test 5: 3 layers instead of 2
echo "=== v105 ETTh2 3layers ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_336_96_v105_3L --model TFGNet_v105 --data ETTh2 \
    --features M --seq_len 336 --label_len 168 --pred_len 96 \
    --e_layers 3 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v105_3L" --gpu ${GPU}

echo ""
echo "=== ETTh2 HP SWEEP RESULTS ==="
for TAG in v105_s512 v105_dm128 v105_mse v105_d005 v105_3L; do
    result=$(grep -A1 "ETTh2.*96_${TAG}" result_long_term_forecast.txt | grep "mse:" | tail -1)
    echo "ETTh2 ${TAG}: ${result}"
done
# Test 6: FreDF loss (frequency domain regularization)
echo "=== v105 ETTh2 FreDF ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_336_96_v105_fredf --model TFGNet_v105 --data ETTh2 \
    --features M --seq_len 336 --label_len 168 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp --use_fredf --lambda_fredf 0.1 \
    --des "v105_fredf" --gpu ${GPU}

# Test 7: batch_size=64
echo "=== v105 ETTh2 bs64 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_336_96_v105_bs64 --model TFGNet_v105 --data ETTh2 \
    --features M --seq_len 336 --label_len 168 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 64 --learning_rate 0.001 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v105_bs64" --gpu ${GPU}

# Test 8: lr=0.0003 (lower lr)
echo "=== v105 ETTh2 lr3e4 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_336_96_v105_lr3e4 --model TFGNet_v105 --data ETTh2 \
    --features M --seq_len 336 --label_len 168 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.0003 \
    --train_epochs 20 --patience 5 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v105_lr3e4" --gpu ${GPU}

echo ""
echo "=== ETTh2 HP SWEEP RESULTS ==="
for TAG in v105_s512 v105_dm128 v105_mse v105_d005 v105_3L v105_fredf v105_bs64 v105_lr3e4; do
    result=$(grep -A1 "ETTh2.*96_${TAG}" result_long_term_forecast.txt | grep "mse:" | tail -1)
    echo "ETTh2 ${TAG}: ${result}"
done
echo ""
echo "Reference: v105 best ETTh2=0.2737 (lr=1e-3, ps16, patience=3)"
