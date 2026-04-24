#!/bin/bash
# Test v130 (linear channel mixing), v131 (SA channel mixing), v132 (global cycle embedding)
# All on ETTh1 s336 and ETTh2 s512
GPU=0

# --- v130: Linear Channel Mixing ---
echo "=== v130 ETTh1 pred=96 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_96_v130 --model TFGNet_v130 --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.0005 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v130" --gpu ${GPU}

echo "=== v130 ETTh2 s512 pred=96 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_512_96_v130 --model TFGNet_v130 --data ETTh2 \
    --features M --seq_len 512 --label_len 256 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v130_s512" --gpu ${GPU}

# --- v131: Self-Attention Channel Mixing ---
echo "=== v131 ETTh1 pred=96 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_96_v131 --model TFGNet_v131 --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.0005 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v131" --gpu ${GPU}

echo "=== v131 ETTh2 s512 pred=96 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_512_96_v131 --model TFGNet_v131 --data ETTh2 \
    --features M --seq_len 512 --label_len 256 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v131_s512" --gpu ${GPU}

# --- v132: Global Cycle Embedding ---
echo "=== v132 ETTh1 pred=96 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_96_v132 --model TFGNet_v132 --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.0005 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v132" --gpu ${GPU}

echo "=== v132 ETTh2 s512 pred=96 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_512_96_v132 --model TFGNet_v132 --data ETTh2 \
    --features M --seq_len 512 --label_len 256 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v132_s512" --gpu ${GPU}

echo ""
echo "=== v130/v131/v132 RESULTS ==="
for VER in v130 v131 v132; do
    for DS in ETTh1 ETTh2; do
        result=$(grep -A1 "${DS}.*${VER}" result_long_term_forecast.txt | grep "mse:" | tail -1)
        if [ -n "$result" ]; then
            echo "${DS} ${VER}: ${result}"
        fi
    done
done
echo ""
echo "References: v105 ETTh1=0.3582, ETTh2 s512=0.2704 (seed-avg ~0.274)"
