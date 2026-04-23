#!/bin/bash
# Test seq_len=512 on ETTh1 (since it helped ETTh2: 0.2737 -> 0.2704)
GPU=0

echo "=== v105 ETTh1 seq512 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_512_96_v105_s512 --model TFGNet_v105 --data ETTh1 \
    --features M --seq_len 512 --label_len 256 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.0005 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v105_s512" --gpu ${GPU}

result=$(grep -A1 "ETTh1.*v105_s512" result_long_term_forecast.txt | grep "mse:" | tail -1)
echo "ETTh1 seq512: ${result}"
echo "Reference: v105 base ETTh1=0.3582, xPatch=0.355"
