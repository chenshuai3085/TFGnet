#!/bin/bash
# Quick test: v41 Multi-Resolution + v33c recipe improvements
# Test on ETTh1 + ETTh2 to verify both periodic and non-periodic data

GPU=0
EPOCHS=15

# ---- v41 + ATAN_MAE (seq336) on ETTh1 ----
echo "=== v41 ETTh1 ==="
MODEL=TFGNet_v41
NAME=v41_s336_atan
for PRED in 96 192 336 720; do
  echo "=== ETTh1 pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 16 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --gpu ${GPU}
done

# ---- v41 on ETTh2 (non-periodic, biggest gap) ----
echo "=== v41 ETTh2 ==="
for PRED in 96 720; do
  echo "=== ETTh2 pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh2.csv \
    --model_id ETTh2_336_${PRED}_${NAME} --model ${MODEL} --data ETTh2 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 16 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --gpu ${GPU}
done

# ---- v33c with AdamW + sigmoid LR + 30 epochs (recipe test) ----
echo "=== v33c recipe: AdamW+sigmoid+30ep ==="
MODEL=TFGNet_v33c
NAME=v33c_recipe
for PRED in 96 192 336 720; do
  echo "=== ETTh1 pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 16 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs 30 --patience 5 --batch_size 32 --learning_rate 0.001 --lradj sigmoid \
    --loss ATAN_MAE --weight_decay 0.01 --gpu ${GPU}
done

echo "=== RESULTS ==="
echo "--- v41 ETTh1 ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v41_s336_atan" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done
echo "--- v41 ETTh2 ---"
for pred in 96 720; do
  result=$(grep -A1 "ETTh2_336_${pred}_v41_s336_atan" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done
echo "--- v33c recipe ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v33c_recipe" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done
echo "--- v33c baseline ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v33c_s336_atan" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done
echo "--- v33c ETTh2 baseline ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh2_336_${pred}_v33c_s336_atan" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done
