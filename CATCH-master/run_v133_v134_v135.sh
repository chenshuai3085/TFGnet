#!/bin/bash
# Test v133 (feature-level cross-channel), v134 (dual-scale PatchMLP), v135 (enhanced freq branch)
GPU=0

for VER in v133 v134 v135; do
    echo "=== ${VER} ETTh1 pred=96 ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
        --model_id ETTh1_336_96_${VER} --model TFGNet_${VER} --data ETTh1 \
        --features M --seq_len 336 --label_len 168 --pred_len 96 \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.0005 \
        --train_epochs 15 --patience 3 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --des "${VER}" --gpu ${GPU}

    echo "=== ${VER} ETTh2 s512 pred=96 ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
        --model_id ETTh2_512_96_${VER} --model TFGNet_${VER} --data ETTh2 \
        --features M --seq_len 512 --label_len 256 --pred_len 96 \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
        --train_epochs 15 --patience 3 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --des "${VER}_s512" --gpu ${GPU}
done

echo ""
echo "=== v133/v134/v135 RESULTS ==="
for VER in v133 v134 v135; do
    for DS in ETTh1 ETTh2; do
        result=$(grep -A1 "${DS}.*${VER}" result_long_term_forecast.txt | grep "mse:" | tail -1)
        if [ -n "$result" ]; then
            echo "${DS} ${VER}: ${result}"
        fi
    done
done
echo ""
echo "References: v105 ETTh1=0.3582, ETTh2 s512=0.2704"
echo "v130-v132: ETTh1 best=0.3618(v132), ETTh2 best=0.2699(v132)"
