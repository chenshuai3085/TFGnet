#!/bin/bash
# Test v105 with input_len=96 (standard benchmark setting)
# Many SOTA methods (PatchMLP, GTR, etc.) use input_len=96
GPU=0

echo "=== v105 ETTh1 s96 pred=96 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_96_96_v105 --model TFGNet_v105 --data ETTh1 \
    --features M --seq_len 96 --label_len 48 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "s96" --gpu ${GPU}

echo "=== v105 ETTh2 s96 pred=96 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_96_96_v105 --model TFGNet_v105 --data ETTh2 \
    --features M --seq_len 96 --label_len 48 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "s96" --gpu ${GPU}

echo ""
echo "=== v105 s96 RESULTS ==="
for DS in ETTh1 ETTh2; do
    result=$(grep -A1 "${DS}_96_96.*s96" result_long_term_forecast.txt | grep "mse:" | tail -1)
    if [ -n "$result" ]; then
        echo "${DS} s96: ${result}"
    fi
done
echo ""
echo "Reference: v105 ETTh1(s336)=0.3582, ETTh2(s512)=0.2704"
echo "Published: xPatch ETTh1=0.355, ETTh2=0.229 (both s96, averaged)"
