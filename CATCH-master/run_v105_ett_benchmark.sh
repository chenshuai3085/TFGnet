#!/bin/bash
# Full ETT benchmark: v105 with best settings per dataset
# 4 datasets × 4 pred_lens = 16 experiments
GPU=0

# ---- ETTh1 (s336, lr=0.0005, ps=24) ----
for PL in 96 192 336 720; do
    LL=$((PL > 168 ? PL / 2 : 168))
    echo "=== v105 ETTh1 pred=${PL} ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
        --model_id ETTh1_336_${PL}_v105_bench --model TFGNet_v105 --data ETTh1 \
        --features M --seq_len 336 --label_len ${LL} --pred_len ${PL} \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.0005 \
        --train_epochs 15 --patience 3 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --des "v105_bench" --gpu ${GPU}
done

# ---- ETTh2 (s512, lr=0.001, ps=16) ----
for PL in 96 192 336 720; do
    LL=$((PL > 256 ? PL / 2 : 256))
    echo "=== v105 ETTh2 s512 pred=${PL} ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
        --model_id ETTh2_512_${PL}_v105_bench --model TFGNet_v105 --data ETTh2 \
        --features M --seq_len 512 --label_len ${LL} --pred_len ${PL} \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
        --train_epochs 15 --patience 3 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --des "v105_bench" --gpu ${GPU}
done

# ---- ETTm1 (s336, lr=0.001, ps=16) ----
for PL in 96 192 336 720; do
    LL=$((PL > 168 ? PL / 2 : 168))
    echo "=== v105 ETTm1 pred=${PL} ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ETTm1.csv \
        --model_id ETTm1_336_${PL}_v105_bench --model TFGNet_v105 --data ETTm1 \
        --features M --seq_len 336 --label_len ${LL} --pred_len ${PL} \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
        --train_epochs 15 --patience 3 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --des "v105_bench" --gpu ${GPU}
done

# ---- ETTm2 (s336, lr=0.001, ps=16) ----
for PL in 96 192 336 720; do
    LL=$((PL > 168 ? PL / 2 : 168))
    echo "=== v105 ETTm2 pred=${PL} ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ETTm2.csv \
        --model_id ETTm2_336_${PL}_v105_bench --model TFGNet_v105 --data ETTm2 \
        --features M --seq_len 336 --label_len ${LL} --pred_len ${PL} \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
        --train_epochs 15 --patience 3 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --des "v105_bench" --gpu ${GPU}
done

echo ""
echo "=== FULL ETT BENCHMARK RESULTS ==="
echo ""
echo "| Dataset | pred_len | MSE | MAE |"
echo "|---------|----------|-----|-----|"
for DS in ETTh1 ETTh2 ETTm1 ETTm2; do
    for PL in 96 192 336 720; do
        result=$(grep -A1 "${DS}.*${PL}_v105_bench" result_long_term_forecast.txt | grep "mse:" | tail -1)
        if [ -n "$result" ]; then
            mse=$(echo "$result" | grep -oP 'mse:\K[0-9.]+')
            mae=$(echo "$result" | grep -oP 'mae:\K[0-9.]+')
            echo "| ${DS} | ${PL} | ${mse} | ${mae} |"
        fi
    done
done
echo ""
echo "Published references (input_len=96, averaged):"
echo "  GTR: ETTh1=0.470, ETTh2=0.372, ETTm1=0.387, ETTm2=0.283"
echo "  PatchMLP: ETTh1=0.374, ETTh2=0.269, ETTm1=0.349, ETTm2=0.171"
echo "  iTransformer: ETTh1=0.454, ETTh2=0.395, ETTm1=0.407, ETTm2=0.178"
