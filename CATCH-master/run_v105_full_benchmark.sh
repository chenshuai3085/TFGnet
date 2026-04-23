#!/bin/bash
# Full benchmark: v105 with best settings per dataset
# ETTh1: lr=0.0005, ps=24, ATAN_MAE (seq_len to be determined by ETTh1 s512 test)
# ETTh2: lr=0.001, ps=16, ATAN_MAE, seq_len=512
# ETTm1/ETTm2: lr=0.001, ps=16
# Weather/Electricity/Traffic: lr=0.001, ps=16
GPU=0

# ---- ETTh1 (all pred_lens) ----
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

# ---- ETTh2 (all pred_lens, seq_len=512) ----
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

# ---- ETTm1 (all pred_lens) ----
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

# ---- ETTm2 (all pred_lens) ----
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

# ---- Weather (all pred_lens) ----
for PL in 96 192 336 720; do
    LL=$((PL > 168 ? PL / 2 : 168))
    echo "=== v105 Weather pred=${PL} ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path weather.csv \
        --model_id Weather_336_${PL}_v105_bench --model TFGNet_v105 --data custom \
        --features M --seq_len 336 --label_len ${LL} --pred_len ${PL} \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
        --train_epochs 15 --patience 3 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --des "v105_bench" --gpu ${GPU}
done

# ---- Electricity (all pred_lens) ----
for PL in 96 192 336 720; do
    LL=$((PL > 168 ? PL / 2 : 168))
    echo "=== v105 Electricity pred=${PL} ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path electricity.csv \
        --model_id ECL_336_${PL}_v105_bench --model TFGNet_v105 --data custom \
        --features M --seq_len 336 --label_len ${LL} --pred_len ${PL} \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
        --train_epochs 15 --patience 3 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --des "v105_bench" --gpu ${GPU}
done

# ---- Traffic (all pred_lens) ----
for PL in 96 192 336 720; do
    LL=$((PL > 168 ? PL / 2 : 168))
    echo "=== v105 Traffic pred=${PL} ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path traffic.csv \
        --model_id Traffic_336_${PL}_v105_bench --model TFGNet_v105 --data custom \
        --features M --seq_len 336 --label_len ${LL} --pred_len ${PL} \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
        --train_epochs 15 --patience 3 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --des "v105_bench" --gpu ${GPU}
done

echo ""
echo "=== FULL BENCHMARK RESULTS ==="
for DS in ETTh1 ETTh2 ETTm1 ETTm2 Weather ECL Traffic; do
    for PL in 96 192 336 720; do
        if [ "$DS" == "ETTh2" ]; then
            SL=512
        else
            SL=336
        fi
        result=$(grep -A1 "${DS}_${SL}_${PL}_v105_bench" result_long_term_forecast.txt | grep "mse:" | tail -1)
        if [ -n "$result" ]; then
            echo "${DS} pred=${PL}: ${result}"
        fi
    done
done
