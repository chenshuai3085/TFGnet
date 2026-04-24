#!/bin/bash
# v138: Attention-based token mixing + Extended training experiments
GPU=0

# v138 on both datasets
echo "=== v138 ETTh1 pred=96 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_96_v138 --model TFGNet_v138 --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.0005 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v138" --gpu ${GPU}

echo "=== v138 ETTh2 s512 pred=96 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_512_96_v138 --model TFGNet_v138 --data ETTh2 \
    --features M --seq_len 512 --label_len 256 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v138_s512" --gpu ${GPU}

# Extended training: v105 ETTh2 with 30 epochs + lower lr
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

# Extended training: v105 ETTh2 with dropout=0.2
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

# Extended training: v105 ETTh2 with MSE loss (compare against ATAN_MAE)
echo "=== v105 ETTh2 MSE loss ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_512_96_v105_mse --model TFGNet_v105 --data ETTh2 \
    --features M --seq_len 512 --label_len 256 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss MSE --use_amp \
    --des "mse_loss" --gpu ${GPU}

echo ""
echo "=== ALL RESULTS ==="
for TAG in v138 "30ep_lr3e4" "d02" "mse_loss"; do
    for DS in ETTh1 ETTh2; do
        result=$(grep -A1 "${DS}.*${TAG}" result_long_term_forecast.txt | grep "mse:" | tail -1)
        if [ -n "$result" ]; then
            echo "${DS} ${TAG}: ${result}"
        fi
    done
done
echo ""
echo "Reference: v105 ETTh1=0.3582, ETTh2=0.2704"
