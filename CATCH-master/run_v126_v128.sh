#!/bin/bash
# v126-v128: GFMixer-inspired improvements
# v126: Fourier Self-Attention (replaces ReImBlock)
# v127: Enhanced TGB with per-timestep gating
# v128: Combined FSA + Enhanced TGB
# Also: v105 with patience=5 as training recipe control
#
# Dataset-specific optimal recipes (from v105 tuning):
# ETTh1: lr=0.0005, Adam, 15ep, ps24
# ETTh2: lr=0.001, Adam, 15ep, ps16
GPU=0

# --- v105 with patience=5 (training recipe control) ---
echo "=== v105 patience=5 ETTh1 pred=96 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_96_v105p5 --model TFGNet_v105 --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.0005 \
    --train_epochs 20 --patience 5 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v105p5" --gpu ${GPU}

echo "=== v105 patience=5 ETTh2 pred=96 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_336_96_v105p5 --model TFGNet_v105 --data ETTh2 \
    --features M --seq_len 336 --label_len 168 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
    --train_epochs 20 --patience 5 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v105p5" --gpu ${GPU}

# --- v126: Fourier Self-Attention ---
for DS in ETTh1 ETTh2; do
    if [ "$DS" == "ETTh1" ]; then
        LR=0.0005; NH=24
    else
        LR=0.001; NH=16
    fi
    echo "=== TFGNet_v126 ${DS} pred=96 ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ${DS}.csv \
        --model_id ${DS}_336_96_v126 --model TFGNet_v126 --data ${DS} \
        --features M --seq_len 336 --label_len 168 --pred_len 96 \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads ${NH} \
        --dropout 0.1 --batch_size 32 --learning_rate ${LR} \
        --train_epochs 15 --patience 3 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --des "v126" --gpu ${GPU}
done

# --- v127: Enhanced TGB ---
for DS in ETTh1 ETTh2; do
    if [ "$DS" == "ETTh1" ]; then
        LR=0.0005; NH=24
    else
        LR=0.001; NH=16
    fi
    echo "=== TFGNet_v127 ${DS} pred=96 ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ${DS}.csv \
        --model_id ${DS}_336_96_v127 --model TFGNet_v127 --data ${DS} \
        --features M --seq_len 336 --label_len 168 --pred_len 96 \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads ${NH} \
        --dropout 0.1 --batch_size 32 --learning_rate ${LR} \
        --train_epochs 15 --patience 3 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --des "v127" --gpu ${GPU}
done

# --- v128: Combined FSA + Enhanced TGB ---
for DS in ETTh1 ETTh2; do
    if [ "$DS" == "ETTh1" ]; then
        LR=0.0005; NH=24
    else
        LR=0.001; NH=16
    fi
    echo "=== TFGNet_v128 ${DS} pred=96 ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ${DS}.csv \
        --model_id ${DS}_336_96_v128 --model TFGNet_v128 --data ${DS} \
        --features M --seq_len 336 --label_len 168 --pred_len 96 \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads ${NH} \
        --dropout 0.1 --batch_size 32 --learning_rate ${LR} \
        --train_epochs 15 --patience 3 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --des "v128" --gpu ${GPU}
done

echo ""
echo "=== v126-v128 + v105p5 RESULTS ==="
for TAG in v105p5 v126 v127 v128; do
    for DS in ETTh1 ETTh2; do
        result=$(grep -A1 "${DS}_336_96_${TAG}" result_long_term_forecast.txt | grep "mse:" | tail -1)
        echo "${DS} ${TAG}: ${result}"
    done
done
echo ""
echo "References:"
echo "  v105 best ETTh1: 0.3582 (patience=3)"
echo "  v105 best ETTh2: 0.2737 (patience=3)"
echo "  xPatch SOTA:     ETTh1=0.355  ETTh2=0.229"
echo "  GFMixer (WWW26): ETTh1=0.353  ETTh2=0.270"
