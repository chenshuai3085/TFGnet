#!/bin/bash
# Hyperparameter sweep for v105 on ETTh1/ETTh2
# Key insight: v105 baseline recipe (lr=0.001, Adam, 15ep, p=3) was better for ETTh2
# Also test: d_model size, patch_size, learning rate, deeper models
GPU=0
MODEL=TFGNet_v105

# === Sweep 1: LR with baseline-like recipe (Adam, no wd) ===
for LR in 0.0005 0.001 0.002; do
    for DS in ETTh1 ETTh2; do
        TAG="lr${LR}_adam"
        echo "=== ${MODEL} ${DS} ${TAG} ==="
        python -u run.py \
            --is_training 1 --root_path ./data/ --data_path ${DS}.csv \
            --model_id ${DS}_336_96_v105_${TAG} --model ${MODEL} --data ${DS} \
            --features M --seq_len 336 --label_len 168 --pred_len 96 \
            --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
            --dropout 0.1 --batch_size 32 --learning_rate ${LR} \
            --train_epochs 15 --patience 3 --lradj cosine \
            --loss ATAN_MAE --use_amp \
            --des "v105_${TAG}" --gpu ${GPU}
    done
done

# === Sweep 2: Larger d_model (128) with best recipe ===
for DS in ETTh1 ETTh2; do
    echo "=== ${MODEL} ${DS} d128 ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ${DS}.csv \
        --model_id ${DS}_336_96_v105_d128 --model ${MODEL} --data ${DS} \
        --features M --seq_len 336 --label_len 168 --pred_len 96 \
        --e_layers 2 --d_model 128 --d_ff 512 --n_heads 24 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
        --train_epochs 15 --patience 3 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --des "v105_d128" --gpu ${GPU}
done

# === Sweep 3: Deeper model (3 layers) ===
for DS in ETTh1 ETTh2; do
    echo "=== ${MODEL} ${DS} L3 ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ${DS}.csv \
        --model_id ${DS}_336_96_v105_L3 --model ${MODEL} --data ${DS} \
        --features M --seq_len 336 --label_len 168 --pred_len 96 \
        --e_layers 3 --d_model 64 --d_ff 256 --n_heads 24 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
        --train_epochs 15 --patience 3 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --des "v105_L3" --gpu ${GPU}
done

# === Sweep 4: Different patch sizes ===
for PS in 12 16; do
    for DS in ETTh1 ETTh2; do
        echo "=== ${MODEL} ${DS} ps${PS} ==="
        python -u run.py \
            --is_training 1 --root_path ./data/ --data_path ${DS}.csv \
            --model_id ${DS}_336_96_v105_ps${PS} --model ${MODEL} --data ${DS} \
            --features M --seq_len 336 --label_len 168 --pred_len 96 \
            --e_layers 2 --d_model 64 --d_ff 256 --n_heads ${PS} \
            --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
            --train_epochs 15 --patience 3 --lradj cosine \
            --loss ATAN_MAE --use_amp \
            --des "v105_ps${PS}" --gpu ${GPU}
    done
done

# === Sweep 5: Longer training + AdamW on the baseline lr ===
for DS in ETTh1 ETTh2; do
    echo "=== ${MODEL} ${DS} adamw_lr001 ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ${DS}.csv \
        --model_id ${DS}_336_96_v105_adamw001 --model ${MODEL} --data ${DS} \
        --features M --seq_len 336 --label_len 168 --pred_len 96 \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
        --train_epochs 30 --patience 10 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --use_adamw --weight_decay 0.01 \
        --des "v105_adamw001" --gpu ${GPU}
done

echo "=== HYPERPARAM SWEEP RESULTS ==="
for TAG in lr0.0005_adam lr0.001_adam lr0.002_adam d128 L3 ps12 ps16 adamw001; do
    for DS in ETTh1 ETTh2; do
        result=$(grep -A1 "${DS}_336_96_v105_${TAG}" result_long_term_forecast.txt | grep "mse:" | tail -1)
        echo "${DS} ${TAG}: ${result}"
    done
done
echo ""
echo "References:"
echo "  v105 baseline(lr=0.001,Adam,15ep):  ETTh1=0.3632  ETTh2=0.2750"
echo "  v105 Recipe1(lr=0.0005,AdamW,30ep): ETTh1=0.3587  ETTh2=0.2784"
echo "  xPatch SOTA:                         ETTh1=0.355   ETTh2=0.229"
