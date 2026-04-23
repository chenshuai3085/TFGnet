#!/bin/bash
# v124-v125: GTR (Global Temporal Retriever) experiments
# v124: Single-cycle GTR (daily, 24h)
# v125: Multi-cycle GTR (daily + weekly)
#
# These use the temporal mark features (x_mark_enc) to index into
# learnable global cycle embeddings, providing periodic templates
# that complement the lookback window.
#
# Dataset-specific optimal recipes:
# ETTh1: lr=0.0005, Adam, 15ep, patience=3, ps24
# ETTh2: lr=0.001, Adam, 15ep, patience=3, ps16
GPU=0

for MODEL in TFGNet_v124 TFGNet_v125; do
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

    # ETTh2 with its optimal recipe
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

echo "=== v124-v125 RESULTS ==="
for TAG in v124 v125; do
    for DS in ETTh1 ETTh2; do
        result=$(grep -A1 "${DS}_336_96_${TAG}" result_long_term_forecast.txt | grep "mse:" | tail -1)
        echo "${DS} ${TAG}: ${result}"
    done
done
echo ""
echo "References:"
echo "  v105 best ETTh1: 0.3582 (lr=5e-4, Adam, 15ep, ps24)"
echo "  v105 best ETTh2: 0.2737 (lr=1e-3, Adam, 15ep, ps16)"
echo "  xPatch SOTA:     ETTh1=0.355  ETTh2=0.229"
echo "  interPDN SOTA:   ETTh1=0.338  ETTh2=0.223"
