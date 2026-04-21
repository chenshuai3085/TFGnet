#!/bin/bash
# v33c with seq_len=336 (matching PatchTST/DLinear standard settings)
# PatchTST uses seq_len=336 by default, giving it 21 patches (336/16) vs our 4 patches (96/24)
# With seq_len=336 and n_heads=16: patch_size=16, n_patches=21

GPU=0
MODEL=TFGNet_v33c
NAME=v33c_s336
EPOCHS=15
SEQ=336
LABEL=168  # label_len = seq_len // 2
NHEADS=16  # patch_size = 16, giving 336/16 = 21 patches

# ETTh1 first for quick comparison
for PRED in 96 192 336 720; do
  echo "=== ETTh1 L=${SEQ} pred=${PRED} ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_${SEQ}_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len ${SEQ} --label_len ${LABEL} --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads ${NHEADS} --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --gpu ${GPU}
done

echo "=== v33c seq336 ETTh1 complete ==="
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_${SEQ}_${pred}_${NAME}" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  ETTh1-${pred}: ${result}"
done

# Then run all other datasets
for DS in ETTh2 ETTm1 ETTm2; do
  for PRED in 96 192 336 720; do
    echo "=== ${DS} L=${SEQ} pred=${PRED} ==="
    python -u run.py \
      --is_training 1 --root_path ./data/ --data_path ${DS}.csv \
      --model_id ${DS}_${SEQ}_${PRED}_${NAME} --model ${MODEL} --data ${DS} \
      --features M --seq_len ${SEQ} --label_len ${LABEL} --pred_len ${PRED} \
      --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
      --d_model 64 --n_heads ${NHEADS} --d_ff 256 --moving_avg 49 --des "${NAME}" \
      --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
      --gpu ${GPU}
  done
done

echo "=== v33c seq336 full benchmark complete ==="
echo "All Results:"
for ds in ETTh1 ETTh2 ETTm1 ETTm2; do
  for pred in 96 192 336 720; do
    result=$(grep -A1 "${ds}_${SEQ}_${pred}_${NAME}" result_long_term_forecast.txt | grep "mse:" | tail -1)
    echo "  ${ds}-${pred}: ${result}"
  done
done
