#!/bin/bash
# Screen v21 (Gradient-Spectral), v21b (Gradient-Only), v22 (Multi-Scale), v23 (Prototype-Gradient)
# Then run full 20-epoch tests for v17 and best new model
# Baseline: v8c = 0.3723 MSE on ETTh1-96 (20 epochs)

GPU=0

# === PHASE 1: Fast 10-epoch screening ===
EPOCHS=10

# v21, v21b, v22: n_heads doesn't matter (not used)
for model in TFGNet_v21 TFGNet_v21b TFGNet_v22; do
  name=$(echo $model | sed 's/TFGNet_//')
  echo "=== ${name} ETTh1-96 (fast ${EPOCHS}ep) ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_96_96_${name}_fast --model ${model} --data ETTh1 \
    --features M --seq_len 96 --label_len 48 --pred_len 96 \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 4 --d_ff 256 --moving_avg 49 --des "${name}_fast" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.005 --lradj type1 \
    --gpu ${GPU}
done

# v23: n_heads=8 (controls n_prototypes, matching v17's config)
echo "=== v23 ETTh1-96 (fast ${EPOCHS}ep, 8 prototypes) ==="
python -u run.py \
  --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
  --model_id ETTh1_96_96_v23_fast --model TFGNet_v23 --data ETTh1 \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 64 --n_heads 8 --d_ff 256 --moving_avg 49 --des "v23_fast" \
  --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.005 --lradj type1 \
  --gpu ${GPU}

echo "=== Fast screening results ==="
for name in v21 v21b v22 v23; do
  result=$(grep -A1 "ETTh1_96_96_${name}_fast" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  ${name}: ${result}"
done

# === PHASE 2: Full 20-epoch runs for v17 and v23 ===
echo "=== v17 ETTh1-96 (full 20ep, 8 prototypes) ==="
python -u run.py \
  --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
  --model_id ETTh1_96_96_v17_full --model TFGNet_v17 --data ETTh1 \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 64 --n_heads 8 --d_ff 256 --moving_avg 49 --des "v17_full" \
  --itr 1 --train_epochs 20 --batch_size 32 --learning_rate 0.005 --lradj type1 \
  --gpu ${GPU}

echo "=== v23 ETTh1-96 (full 20ep, 8 prototypes) ==="
python -u run.py \
  --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
  --model_id ETTh1_96_96_v23_full --model TFGNet_v23 --data ETTh1 \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 64 --n_heads 8 --d_ff 256 --moving_avg 49 --des "v23_full" \
  --itr 1 --train_epochs 20 --batch_size 32 --learning_rate 0.005 --lradj type1 \
  --gpu ${GPU}

echo "=== All tests complete ==="
echo "Full 20-epoch results:"
for name in v17 v23; do
  result=$(grep -A1 "ETTh1_96_96_${name}_full" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  ${name}: ${result}"
done
echo "Reference: v8c = 0.3723 MSE (20 epochs)"
