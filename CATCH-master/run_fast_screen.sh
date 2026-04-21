#!/bin/bash
# Fast screening of new architectures on ETTh1-96
# Uses 10 epochs (lr becomes negligible by epoch 10 with type1 schedule)
# Baseline: v8c = 0.3723 MSE

GPU=0
EPOCHS=10

for model in TFGNet_v18 TFGNet_v20 TFGNet_v19 TFGNet_v20b TFGNet_v18b TFGNet_v17 TFGNet_v17b; do
  name=$(echo $model | sed 's/TFGNet_//')
  echo "=== ${name} ETTh1-96 (fast ${EPOCHS}ep) ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_96_96_${name}_fast --model ${model} --data ETTh1 \
    --features M --seq_len 96 --label_len 48 --pred_len 96 \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 8 --d_ff 256 --moving_avg 49 --des "${name}_fast" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.005 --lradj type1 \
    --gpu ${GPU}
done

echo "=== Fast screening complete ==="
echo "Results:"
for name in v18 v20 v19 v20b v18b v17 v17b; do
  result=$(grep -A1 "ETTh1_96_96_${name}_fast" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  ${name}: ${result}"
done
