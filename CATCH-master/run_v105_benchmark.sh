#!/bin/bash
# v105 full benchmark: ETTh1 all horizons + ETTm1 all horizons

GPU=0
EPOCHS=15
MODEL=TFGNet_v105

# ETTh1 all horizons
for PRED in 96 192 336 720; do
    echo "=== ${MODEL} ETTh1 pred=${PRED} ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
        --model_id ETTh1_336_${PRED}_v105 --model ${MODEL} --data ETTh1 \
        --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
        --train_epochs ${EPOCHS} --patience 3 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --des "v105_benchmark" --gpu ${GPU}
done

# ETTm1 all horizons
for PRED in 96 192 336 720; do
    echo "=== ${MODEL} ETTm1 pred=${PRED} ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ETTm1.csv \
        --model_id ETTm1_336_${PRED}_v105 --model ${MODEL} --data ETTm1 \
        --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
        --train_epochs ${EPOCHS} --patience 3 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --des "v105_benchmark" --gpu ${GPU}
done

# ETTh2 all horizons
for PRED in 96 192 336 720; do
    echo "=== ${MODEL} ETTh2 pred=${PRED} ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
        --model_id ETTh2_336_${PRED}_v105 --model ${MODEL} --data ETTh2 \
        --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
        --train_epochs ${EPOCHS} --patience 3 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --des "v105_benchmark" --gpu ${GPU}
done

# ETTm2 all horizons
for PRED in 96 192 336 720; do
    echo "=== ${MODEL} ETTm2 pred=${PRED} ==="
    python -u run.py \
        --is_training 1 --root_path ./data/ --data_path ETTm2.csv \
        --model_id ETTm2_336_${PRED}_v105 --model ${MODEL} --data ETTm2 \
        --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
        --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
        --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
        --train_epochs ${EPOCHS} --patience 3 --lradj cosine \
        --loss ATAN_MAE --use_amp \
        --des "v105_benchmark" --gpu ${GPU}
done

echo "==============================="
echo "=== ETTh1 RESULTS ==="
for PRED in 96 192 336 720; do
    result=$(grep -A1 "ETTh1_336_${PRED}_v105" result_long_term_forecast.txt | grep "mse:" | tail -1)
    echo "ETTh1 pred=${PRED}: ${result}"
done

echo "=== ETTm1 RESULTS ==="
for PRED in 96 192 336 720; do
    result=$(grep -A1 "ETTm1_336_${PRED}_v105" result_long_term_forecast.txt | grep "mse:" | tail -1)
    echo "ETTm1 pred=${PRED}: ${result}"
done

echo "=== ETTh2 RESULTS ==="
for PRED in 96 192 336 720; do
    result=$(grep -A1 "ETTh2_336_${PRED}_v105" result_long_term_forecast.txt | grep "mse:" | tail -1)
    echo "ETTh2 pred=${PRED}: ${result}"
done

echo "=== ETTm2 RESULTS ==="
for PRED in 96 192 336 720; do
    result=$(grep -A1 "ETTm2_336_${PRED}_v105" result_long_term_forecast.txt | grep "mse:" | tail -1)
    echo "ETTm2 pred=${PRED}: ${result}"
done
