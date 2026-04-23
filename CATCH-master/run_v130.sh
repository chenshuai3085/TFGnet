#!/bin/bash
# v130: v105 + Lightweight Channel Mixing (PatchMLP-inspired)
# Also test v105 with seq_len=96 (PatchMLP's default)
GPU=0

# v130 on ETTh1 (seq_len=336)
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

# v130 on ETTh2 (seq_len=336)
echo "=== v130 ETTh2 pred=96 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_336_96_v130 --model TFGNet_v130 --data ETTh2 \
    --features M --seq_len 336 --label_len 168 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v130" --gpu ${GPU}

# v130 on ETTh2 (seq_len=512, best HP)
echo "=== v130 ETTh2 s512 pred=96 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_512_96_v130_s512 --model TFGNet_v130 --data ETTh2 \
    --features M --seq_len 512 --label_len 256 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v130_s512" --gpu ${GPU}

# v105 with seq_len=96 (PatchMLP default)
echo "=== v105 ETTh1 s96 pred=96 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_96_96_v105_s96 --model TFGNet_v105 --data ETTh1 \
    --features M --seq_len 96 --label_len 48 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.0005 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v105_s96" --gpu ${GPU}

echo "=== v105 ETTh2 s96 pred=96 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_96_96_v105_s96 --model TFGNet_v105 --data ETTh2 \
    --features M --seq_len 96 --label_len 48 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v105_s96" --gpu ${GPU}

echo ""
echo "=== v130 + s96 RESULTS ==="
for TAG in v130 v130_s512 v105_s96; do
    for DS in ETTh1 ETTh2; do
        result=$(grep -A1 "${DS}.*${TAG}" result_long_term_forecast.txt | grep "mse:" | tail -1)
        if [ -n "$result" ]; then
            echo "${DS} ${TAG}: ${result}"
        fi
    done
done
echo ""
echo "References: v105 ETTh1=0.3582, ETTh2=0.2737, ETTh2 s512=0.2704"
