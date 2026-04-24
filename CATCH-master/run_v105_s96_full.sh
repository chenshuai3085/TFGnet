#!/bin/bash
# Full benchmark: v105 with input_len=96 (standard setting for fair comparison)
# Matches the published comparison table setting
GPU=0

# ---- ETTh1 s96 ----
for PL in 96 192 336 720; do
    echo "=== v105 ETTh1 s96 pred=${PL} ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
        --model_id ETTh1_96_${PL}_v105_s96 --model TFGNet_v105 --data ETTh1 \
        --features M --seq_len 96 --label_len 48 --pred_len ${PL} \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.0005 \
        --train_epochs 15 --patience 3 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --des "v105_s96" --gpu ${GPU}
done

# ---- ETTh2 s96 ----
for PL in 96 192 336 720; do
    echo "=== v105 ETTh2 s96 pred=${PL} ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
        --model_id ETTh2_96_${PL}_v105_s96 --model TFGNet_v105 --data ETTh2 \
        --features M --seq_len 96 --label_len 48 --pred_len ${PL} \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
        --train_epochs 15 --patience 3 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --des "v105_s96" --gpu ${GPU}
done

# ---- ETTm1 s96 ----
for PL in 96 192 336 720; do
    echo "=== v105 ETTm1 s96 pred=${PL} ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ETTm1.csv \
        --model_id ETTm1_96_${PL}_v105_s96 --model TFGNet_v105 --data ETTm1 \
        --features M --seq_len 96 --label_len 48 --pred_len ${PL} \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
        --train_epochs 15 --patience 3 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --des "v105_s96" --gpu ${GPU}
done

# ---- ETTm2 s96 ----
for PL in 96 192 336 720; do
    echo "=== v105 ETTm2 s96 pred=${PL} ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ETTm2.csv \
        --model_id ETTm2_96_${PL}_v105_s96 --model TFGNet_v105 --data ETTm2 \
        --features M --seq_len 96 --label_len 48 --pred_len ${PL} \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
        --train_epochs 15 --patience 3 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --des "v105_s96" --gpu ${GPU}
done

echo ""
echo "=== FULL s96 BENCHMARK RESULTS ==="
echo ""
echo "| Dataset | pred_len | MSE | MAE |"
echo "|---------|----------|-----|-----|"
for DS in ETTh1 ETTh2 ETTm1 ETTm2; do
    for PL in 96 192 336 720; do
        result=$(grep -A1 "${DS}_96_${PL}_v105_s96" result_long_term_forecast.txt | grep "mse:" | tail -1)
        if [ -n "$result" ]; then
            mse=$(echo "$result" | grep -oP 'mse:\K[0-9.]+')
            mae=$(echo "$result" | grep -oP 'mae:\K[0-9.]+')
            echo "| ${DS} | ${PL} | ${mse} | ${mae} |"
        fi
    done
done
echo ""
echo "Published SOTA (input_len=96):"
echo "  interPDN avg: ETTh1=0.378, ETTh2=0.293, ETTm1=0.337, ETTm2=0.239"
echo "  xPatch avg:   ETTh1=0.395, ETTh2=0.395, ETTm1=0.344, ETTm2=0.243"
echo "  iTransformer: ETTh1=0.418, ETTh2=0.340, ETTm1=0.348, ETTm2=0.288"
