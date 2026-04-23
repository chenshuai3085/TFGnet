#!/bin/bash
# v120-v122: Channel mixing experiments
# v120: Post-processing channel attention
# v121: Multi-scale patching (12+24)
# v122: Cross-channel FiLM conditioning
#
# Strategy: Use dataset-specific optimal recipes
# ETTh1: lr=0.0005, Adam, 15ep, patience=3 (best: 0.3582)
# ETTh2: lr=0.001, Adam, 15ep, patience=3 (best: 0.2750)
GPU=0

for MODEL in TFGNet_v120 TFGNet_v121 TFGNet_v122 TFGNet_v123; do
    TAG=$(echo $MODEL | sed 's/TFGNet_//')

    # ETTh1 with its optimal recipe
    echo "=== ${MODEL} ETTh1 pred=96 ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
        --model_id ETTh1_336_96_${TAG} --model ${MODEL} --data ETTh1 \
        --features M --seq_len 336 --label_len 168 --pred_len 96 \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.0005 \
        --train_epochs 15 --patience 3 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --des "${TAG}" --gpu ${GPU}

    # ETTh2 with its optimal recipe + optimal patch_size=16
    echo "=== ${MODEL} ETTh2 pred=96 ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
        --model_id ETTh2_336_96_${TAG} --model ${MODEL} --data ETTh2 \
        --features M --seq_len 336 --label_len 168 --pred_len 96 \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
        --train_epochs 15 --patience 3 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --des "${TAG}" --gpu ${GPU}
done

# === Also test v105 baseline with ps16+lr=0.0005 on ETTh2 (cross-combo) ===
echo "=== v105 ETTh2 ps16_lr5e4 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_336_96_v105_ps16_lr5e4 --model TFGNet_v105 --data ETTh2 \
    --features M --seq_len 336 --label_len 168 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.0005 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v105_ps16_lr5e4" --gpu ${GPU}

echo "=== v120-v123 RESULTS ==="
for TAG in v120 v121 v122 v123; do
    for DS in ETTh1 ETTh2; do
        result=$(grep -A1 "${DS}_336_96_${TAG}" result_long_term_forecast.txt | grep "mse:" | tail -1)
        echo "${DS} ${TAG}: ${result}"
    done
done
result=$(grep -A1 "ETTh2_336_96_v105_ps16_lr5e4" result_long_term_forecast.txt | grep "mse:" | tail -1)
echo "ETTh2 v105_ps16_lr5e4: ${result}"
echo ""
echo "References:"
echo "  v105 best ETTh1: 0.3582 (lr=5e-4, Adam, 15ep, ps24)"
echo "  v105 best ETTh2: 0.2737 (lr=1e-3, Adam, 15ep, ps16)"
echo "  xPatch SOTA:     ETTh1=0.355  ETTh2=0.229"
echo "  interPDN SOTA:   ETTh1=0.338  ETTh2=0.223"
