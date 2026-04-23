#!/bin/bash
# v129: v105 + TimeAlign-inspired reconstruction regularization
# Tests both seq_len=336 (base) and seq_len=512 (best HP finding)
GPU=0

# v129 on ETTh1 (seq_len=336, lr=0.0005, ps24)
echo "=== v129 ETTh1 pred=96 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_96_v129 --model TFGNet_v129 --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.0005 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v129" --gpu ${GPU}

# v129 on ETTh2 (seq_len=336, lr=0.001, ps16)
echo "=== v129 ETTh2 pred=96 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_336_96_v129 --model TFGNet_v129 --data ETTh2 \
    --features M --seq_len 336 --label_len 168 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v129" --gpu ${GPU}

# v129 on ETTh2 with seq_len=512 (best HP)
echo "=== v129 ETTh2 s512 pred=96 ==="
python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_512_96_v129_s512 --model TFGNet_v129 --data ETTh2 \
    --features M --seq_len 512 --label_len 256 --pred_len 96 \
    --e_layers 2 --d_model 64 --d_ff 256 --n_heads 16 \
    --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
    --train_epochs 15 --patience 3 --lradj cosine \
    --loss ATAN_MAE --use_amp \
    --des "v129_s512" --gpu ${GPU}

echo ""
echo "=== v129 RESULTS ==="
for TAG in v129 v129_s512; do
    for DS in ETTh1 ETTh2; do
        result=$(grep -A1 "${DS}.*${TAG}" result_long_term_forecast.txt | grep "mse:" | tail -1)
        if [ -n "$result" ]; then
            echo "${DS} ${TAG}: ${result}"
        fi
    done
done
echo ""
echo "References:"
echo "  v105 ETTh1=0.3582, ETTh2=0.2737"
echo "  v105 s512 ETTh2=0.2704"
echo "  xPatch: ETTh1=0.355, ETTh2=0.229"
