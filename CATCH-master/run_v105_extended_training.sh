#!/bin/bash
# Extended training experiments for v105
# Test: longer training, warmup, different LR schedules
GPU=0

# Exp1: 30 epochs, lr=0.0003, patience=5
echo "=== v105 ETTh2 30ep lr=3e-4 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_512_96_v105_30ep --model TFGNet_v105 --data ETTh2 \
    --features M --seq_len 512 --label_len 256 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.0003 \
    --train_epochs 30 --patience 5 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "30ep_lr3e4" --gpu ${GPU}

# Exp2: 50 epochs, lr=0.0005, patience=7
echo "=== v105 ETTh2 50ep lr=5e-4 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_512_96_v105_50ep --model TFGNet_v105 --data ETTh2 \
    --features M --seq_len 512 --label_len 256 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.0005 \
    --train_epochs 50 --patience 7 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "50ep_lr5e4" --gpu ${GPU}

# Exp3: Larger batch (64), more epochs
echo "=== v105 ETTh2 bs64 30ep ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_512_96_v105_bs64 --model TFGNet_v105 --data ETTh2 \
    --features M --seq_len 512 --label_len 256 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 64 --learning_rate 0.002 \
    --train_epochs 30 --patience 5 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "bs64_30ep" --gpu ${GPU}

# Exp4: Dropout 0.2 (more regularization)
echo "=== v105 ETTh2 dropout=0.2 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_512_96_v105_d02 --model TFGNet_v105 --data ETTh2 \
    --features M --seq_len 512 --label_len 256 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.2 --batch_size 32 --learning_rate 0.001 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "d02" --gpu ${GPU}

echo ""
echo "=== Extended Training RESULTS ==="
for EXP in "30ep_lr3e4" "50ep_lr5e4" "bs64_30ep" "d02"; do
    result=$(grep -A1 "ETTh2.*${EXP}" result_long_term_forecast.txt | grep "mse:" | tail -1)
    if [ -n "$result" ]; then
        echo "ETTh2 ${EXP}: ${result}"
    fi
done
echo ""
echo "Reference: v105 ETTh2 s512 baseline=0.2704"
