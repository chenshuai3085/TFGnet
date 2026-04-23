#!/bin/bash
# Retry failed experiments + new models
# v113 failed (killed during test), v112 failed (fixed in-place bug)
GPU=0

# === v113: v105 + RevIN affine=True only (retry) ===
for DS in ETTh1 ETTh2; do
    echo "=== TFGNet_v113 ${DS} pred=96 ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ${DS}.csv \
        --model_id ${DS}_336_96_v113 --model TFGNet_v113 --data ${DS} \
        --features M --seq_len 336 --label_len 168 --pred_len 96 \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.0005 \
        --train_epochs 30 --patience 10 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --use_adamw --weight_decay 0.01 \
        --des "v113_affine" --gpu ${GPU}
done

# === v112: EMA decomposition + RevIN affine (fixed in-place bug) ===
for DS in ETTh1 ETTh2; do
    echo "=== TFGNet_v112 ${DS} pred=96 ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ${DS}.csv \
        --model_id ${DS}_336_96_v112 --model TFGNet_v112 --data ${DS} \
        --features M --seq_len 336 --label_len 168 --pred_len 96 \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.0005 \
        --train_epochs 30 --patience 10 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --use_adamw --weight_decay 0.01 \
        --des "v112_ema_affine" --gpu ${GPU}
done

# === v114: Adaptive Frequency Bypass ===
for DS in ETTh1 ETTh2; do
    echo "=== TFGNet_v114 ${DS} pred=96 ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ${DS}.csv \
        --model_id ${DS}_336_96_v114 --model TFGNet_v114 --data ${DS} \
        --features M --seq_len 336 --label_len 168 --pred_len 96 \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.0005 \
        --train_epochs 30 --patience 10 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --use_adamw --weight_decay 0.01 \
        --des "v114_freqbypass" --gpu ${GPU}
done

# === v115: Pure Time-Domain (no freq branch) ===
for DS in ETTh1 ETTh2; do
    echo "=== TFGNet_v115 ${DS} pred=96 ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ${DS}.csv \
        --model_id ${DS}_336_96_v115 --model TFGNet_v115 --data ${DS} \
        --features M --seq_len 336 --label_len 168 --pred_len 96 \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.0005 \
        --train_epochs 30 --patience 10 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --use_adamw --weight_decay 0.01 \
        --des "v115_nofreq" --gpu ${GPU}
done

# === v116: Overlapping Patches + RevIN affine ===
for DS in ETTh1 ETTh2; do
    echo "=== TFGNet_v116 ${DS} pred=96 ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ${DS}.csv \
        --model_id ${DS}_336_96_v116 --model TFGNet_v116 --data ${DS} \
        --features M --seq_len 336 --label_len 168 --pred_len 96 \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.0005 \
        --train_epochs 30 --patience 10 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --use_adamw --weight_decay 0.01 \
        --des "v116_overlap" --gpu ${GPU}
done

# === v117: MovAvg + Overlapping Patches (no freq) ===
for DS in ETTh1 ETTh2; do
    echo "=== TFGNet_v117 ${DS} pred=96 ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ${DS}.csv \
        --model_id ${DS}_336_96_v117 --model TFGNet_v117 --data ${DS} \
        --features M --seq_len 336 --label_len 168 --pred_len 96 \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.0005 \
        --train_epochs 30 --patience 10 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --use_adamw --weight_decay 0.01 \
        --des "v117_movavg_overlap" --gpu ${GPU}
done

# === v118: Fast EMA + Overlapping Patches + FiLM (no freq) ===
for DS in ETTh1 ETTh2; do
    echo "=== TFGNet_v118 ${DS} pred=96 ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ${DS}.csv \
        --model_id ${DS}_336_96_v118 --model TFGNet_v118 --data ${DS} \
        --features M --seq_len 336 --label_len 168 --pred_len 96 \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.0005 \
        --train_epochs 30 --patience 10 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --use_adamw --weight_decay 0.01 \
        --des "v118_ema_overlap" --gpu ${GPU}
done

# === v119: Probabilistic (v118 + Gaussian NLL) ===
for DS in ETTh1 ETTh2; do
    echo "=== TFGNet_v119 ${DS} pred=96 ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ${DS}.csv \
        --model_id ${DS}_336_96_v119 --model TFGNet_v119 --data ${DS} \
        --features M --seq_len 336 --label_len 168 --pred_len 96 \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.0005 \
        --train_epochs 30 --patience 10 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --use_adamw --weight_decay 0.01 \
        --des "v119_prob" --gpu ${GPU}
done

echo "=== RETRY+NEW RESULTS ==="
for tag in v113 v112 v114 v115 v116 v117 v118 v119; do
    for DS in ETTh1 ETTh2; do
        result=$(grep -A1 "${DS}_336_96_${tag}" result_long_term_forecast.txt | grep "mse:" | tail -1)
        echo "${DS} ${tag}: ${result}"
    done
done
echo ""
echo "References:"
echo "  v105 baseline:  ETTh1=0.3632  ETTh2=0.2750"
echo "  v105 recipe1:   ETTh1=0.3587  ETTh2=0.2784"
echo "  xPatch SOTA:    ETTh1=0.355   ETTh2=0.229"
