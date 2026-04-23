#!/bin/bash
# v46 multi-seed: 5 runs with different seeds to measure variance
# If variance is high, the gap to xPatch might be statistical noise

GPU=0
EPOCHS=15
MODEL=TFGNet_v46

for SEED in 2021 42 789; do
  for PRED in 96 192 336 720; do
    echo "=== ETTh1 pred=${PRED} seed=${SEED} ==="
    python -u run.py \
      --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
      --model_id ETTh1_336_${PRED}_v46_seed${SEED} --model ${MODEL} --data ETTh1 \
      --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
      --e_layers 2 --d_model 64 --d_ff 256 --n_heads 24 \
      --dropout 0.1 --batch_size 32 --learning_rate 0.001 \
      --train_epochs ${EPOCHS} --patience 3 --lradj cosine \
      --loss ATAN_MAE --use_amp \
      --des "v46_seed${SEED}" --gpu ${GPU} --seed ${SEED}
  done
done

echo "=== MULTI-SEED RESULTS ==="
for pred in 96 192 336 720; do
  echo "--- pred=${pred} ---"
  for seed in 2021 42 789; do
    result=$(grep -A1 "ETTh1_336_${pred}_v46_seed${seed}" result_long_term_forecast.txt | grep "mse:" | tail -1)
    echo "  seed=${seed}: ${result}"
  done
done
echo "--- xPatch target ---"
echo "  96=0.355, 192=0.381, 336=0.398, 720=0.446"
