#!/bin/bash
# Multi-horizon experiments for ETTh1 (missing 192), ETTh2, ETTm2, Traffic
# ETTh1 pred_len=96,336,720 already done, need 192 for TFGNet (iTransformer 192 done)

COMMON_ARGS="--seq_len 96 --label_len 48 --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 512 --dropout 0.05 --learning_rate 0.0001 --lradj type2 --train_epochs 20 --patience 5 --gpu 0 --use_amp --auxi_lambda 0.0 --regular_lambda 0.0 --features M"

echo "========== Multi-Horizon Batch 2 =========="

for PRED_LEN in 192 336 720; do
  echo ""
  echo "========== ETTh2 pred_len=${PRED_LEN} =========="

  python run.py --model iTransformer --model_id ETTh2_96_${PRED_LEN} \
    --data ETTh2 --root_path ./data/ --data_path ETTh2.csv \
    --pred_len ${PRED_LEN} --enc_in 7 --dec_in 7 --c_out 7 \
    --batch_size 32 --des iTransformer_baseline --n_prototypes 32 \
    ${COMMON_ARGS} 2>&1 | grep -E "^(mse:|>>>>>>>testing)"

  python run.py --model TFGNet --model_id ETTh2_96_${PRED_LEN} \
    --data ETTh2 --root_path ./data/ --data_path ETTh2.csv \
    --pred_len ${PRED_LEN} --enc_in 7 --dec_in 7 --c_out 7 \
    --batch_size 32 --des TFGNet_v1 --n_prototypes 32 \
    ${COMMON_ARGS} 2>&1 | grep -E "^(mse:|>>>>>>>testing)"

  echo ""
  echo "========== ETTm2 pred_len=${PRED_LEN} =========="

  python run.py --model iTransformer --model_id ETTm2_96_${PRED_LEN} \
    --data ETTm2 --root_path ./data/ --data_path ETTm2.csv \
    --pred_len ${PRED_LEN} --enc_in 7 --dec_in 7 --c_out 7 \
    --batch_size 32 --des iTransformer_baseline --n_prototypes 32 \
    ${COMMON_ARGS} 2>&1 | grep -E "^(mse:|>>>>>>>testing)"

  python run.py --model TFGNet --model_id ETTm2_96_${PRED_LEN} \
    --data ETTm2 --root_path ./data/ --data_path ETTm2.csv \
    --pred_len ${PRED_LEN} --enc_in 7 --dec_in 7 --c_out 7 \
    --batch_size 32 --des TFGNet_v1 --n_prototypes 32 \
    ${COMMON_ARGS} 2>&1 | grep -E "^(mse:|>>>>>>>testing)"
done

echo ""
echo "========== Batch 2 Complete =========="
