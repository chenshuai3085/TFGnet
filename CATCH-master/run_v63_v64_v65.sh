#!/bin/bash
# v63: Residual ReIm (d_hidden=64) + Spectral Dropout (p=0.1)
# v64: Wider Residual ReIm (d_hidden=96) + Spectral Dropout (p=0.15)
# v65: Freq-Only (no PatchMLP/trend_linear/disentangler) + Residual ReIm + SpectralDropout

GPU=0
EPOCHS=15

# --- v63: Residual ReIm + Spectral Dropout ---
echo "========== v63: Residual ReIm + SpectralDropout =========="
MODEL=TFGNet_v63
NAME=v63_reskip

for PRED in 96 192 336 720; do
  echo "=== ETTh1 pred=${PRED} v63 ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --gpu ${GPU}
done

echo "--- v63 Results ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v63_reskip" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done

# --- v64: Wider Residual ReIm + Spectral Dropout ---
echo "========== v64: Wider Residual ReIm (d_hidden=96) =========="
MODEL=TFGNet_v64
NAME=v64_wide96

for PRED in 96 192 336 720; do
  echo "=== ETTh1 pred=${PRED} v64 ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --gpu ${GPU}
done

echo "--- v64 Results ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v64_wide96" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done

# --- v65: Freq-Only Simplified ---
echo "========== v65: Freq-Only (no time branch) =========="
MODEL=TFGNet_v65
NAME=v65_freqonly

for PRED in 96 192 336 720; do
  echo "=== ETTh1 pred=${PRED} v65 ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --gpu ${GPU}
done

echo "--- v65 Results ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v65_freqonly" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done

# --- v66: FITS-Direct Single-Layer ReIm ---
echo "========== v66: FITS-Direct (no bottleneck) =========="
MODEL=TFGNet_v66
NAME=v66_direct

for PRED in 96 192 336 720; do
  echo "=== ETTh1 pred=${PRED} v66 ==="
  python -u run.py \
    --is_training 1 --root_path ./data/ --data_path ETTh1.csv \
    --model_id ETTh1_336_${PRED}_${NAME} --model ${MODEL} --data ETTh1 \
    --features M --seq_len 336 --label_len 168 --pred_len ${PRED} \
    --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 \
    --d_model 64 --n_heads 24 --d_ff 256 --moving_avg 49 --des "${NAME}" \
    --itr 1 --train_epochs ${EPOCHS} --batch_size 32 --learning_rate 0.001 --lradj cosine \
    --loss ATAN_MAE --gpu ${GPU}
done

echo "--- v66 Results ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v66_direct" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done

echo "=== FINAL SUMMARY ==="
echo "--- v63 Residual ReIm + SpectralDropout ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v63_reskip" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done
echo "--- v64 Wider Residual ReIm (d=96) ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v64_wide96" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done
echo "--- v65 Freq-Only ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v65_freqonly" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done
echo "--- v66 FITS-Direct ---"
for pred in 96 192 336 720; do
  result=$(grep -A1 "ETTh1_336_${pred}_v66_direct" result_long_term_forecast.txt | grep "mse:" | tail -1)
  echo "  pred=${pred}: ${result}"
done
echo "--- v46 baseline ---"
echo "  96=0.361, 192=0.402, 336=0.425, 720=0.436"
echo "--- xPatch target ---"
echo "  96=0.355, 192=0.381, 336=0.398, 720=0.446"
