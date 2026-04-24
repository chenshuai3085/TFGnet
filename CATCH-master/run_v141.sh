#!/bin/bash
# v141: GTR (Global Temporal Retriever) + v105 backbone
GPU=0

# v141 ETTh1
echo "=== v141 ETTh1 pred=96 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_96_v141 --model TFGNet_v141 --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.0005 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v141" --gpu ${GPU}

# v141 ETTh2 s512
echo "=== v141 ETTh2 s512 pred=96 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_512_96_v141 --model TFGNet_v141 --data ETTh2 \
    --features M --seq_len 512 --label_len 256 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v141" --gpu ${GPU}

echo ""
echo "=== v141 RESULTS ==="
for DS in ETTh1 ETTh2; do
    result=$(grep -A1 "${DS}.*v141" result_long_term_forecast.txt | grep "mse:" | tail -1)
    if [ -n "$result" ]; then
        echo "${DS} v141: ${result}"
    fi
done
echo ""
echo "Reference: v105 ETTh1=0.3582, ETTh2=0.2704"
