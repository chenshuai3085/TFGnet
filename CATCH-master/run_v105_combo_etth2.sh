#!/bin/bash
# Combine best hyperparameter findings for v105 on ETTh2
# Based on HP sweep results - test combinations of winning settings
GPU=0

# Combo 1: seq_len=512 + d_model=128
echo "=== v105 ETTh2 s512_dm128 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_512_96_v105_s512dm128 --model TFGNet_v105 --data ETTh2 \
    --features M --seq_len 512 --label_len 256 --pred_len 96 \
    --e_layers 2 --d_model 128 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v105_s512dm128" --gpu ${GPU}

# Combo 2: seq_len=512 + dropout=0.05
echo "=== v105 ETTh2 s512_d005 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_512_96_v105_s512d005 --model TFGNet_v105 --data ETTh2 \
    --features M --seq_len 512 --label_len 256 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.05 --batch_size 32 --learning_rate 0.001 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v105_s512d005" --gpu ${GPU}

# Combo 3: seq_len=512 + FreDF
echo "=== v105 ETTh2 s512_fredf ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_512_96_v105_s512fredf --model TFGNet_v105 --data ETTh2 \
    --features M --seq_len 512 --label_len 256 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp --use_fredf --lambda_fredf 0.1 \
    --des "v105_s512fredf" --gpu ${GPU}

# Combo 4: seq_len=512 + lr=0.0003 + patience=5
echo "=== v105 ETTh2 s512_lr3e4 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_512_96_v105_s512lr3e4 --model TFGNet_v105 --data ETTh2 \
    --features M --seq_len 512 --label_len 256 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.0003 \
    --train_epochs 20 --patience 5 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v105_s512lr3e4" --gpu ${GPU}

# Multi-seed for best single config (seq_len=512, baseline settings)
for SEED in 42 2024 12345; do
    echo "=== v105 ETTh2 s512 seed=${SEED} ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
        --model_id ETTh2_512_96_v105_s512seed${SEED} --model TFGNet_v105 --data ETTh2 \
        --features M --seq_len 512 --label_len 256 --pred_len 96 \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
        --train_epochs 15 --patience 3 --lradj cosine \
        --loss ATAN_MAE --use_amp --seed ${SEED} \
        --des "v105_s512seed${SEED}" --gpu ${GPU}
done

# Combo 5: seq_len=720 (30 days lookback)
echo "=== v105 ETTh2 s720 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_720_96_v105_s720 --model TFGNet_v105 --data ETTh2 \
    --features M --seq_len 720 --label_len 360 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v105_s720" --gpu ${GPU}

echo ""
echo "=== COMBO + MULTI-SEED RESULTS ==="
for TAG in v105_s512dm128 v105_s512d005 v105_s512fredf v105_s512lr3e4 v105_s720 v105_s512seed42 v105_s512seed2024 v105_s512seed12345; do
    result=$(grep -A1 "ETTh2.*${TAG}" result_long_term_forecast.txt | grep "mse:" | tail -1)
    echo "ETTh2 ${TAG}: ${result}"
done
echo ""
echo "Reference: seq512 seed2023=0.2704, v105 base=0.2737, xPatch=0.229, GFMixer=0.270"
