#!/bin/bash
# Multi-horizon experiments for paper
# Run iTransformer and TFGNet on ETTm1, Weather, Electricity for pred_len={192,336,720}
# (pred_len=96 already done for all)

COMMON_ARGS="--seq_len 96 --label_len 48 --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 512 --dropout 0.05 --learning_rate 0.0001 --lradj type2 --train_epochs 20 --patience 5 --gpu 0 --use_amp --auxi_lambda 0.0 --regular_lambda 0.0 --features M"

echo "========== Starting Multi-Horizon Experiments =========="

for PRED_LEN in 192 336 720; do
  echo ""
  echo "========== ETTm1 pred_len=${PRED_LEN} =========="

  # iTransformer
  python run.py --model iTransformer --model_id ETTm1_96_${PRED_LEN} \
    --data ETTm1 --root_path ./data/ --data_path ETTm1.csv \
    --pred_len ${PRED_LEN} --enc_in 7 --dec_in 7 --c_out 7 \
    --batch_size 32 --des iTransformer_baseline --n_prototypes 32 \
    ${COMMON_ARGS} 2>&1 | grep -E "^(mse:|>>>>>>>testing)"

  # TFGNet
  python run.py --model TFGNet --model_id ETTm1_96_${PRED_LEN} \
    --data ETTm1 --root_path ./data/ --data_path ETTm1.csv \
    --pred_len ${PRED_LEN} --enc_in 7 --dec_in 7 --c_out 7 \
    --batch_size 32 --des TFGNet_v1 --n_prototypes 32 \
    ${COMMON_ARGS} 2>&1 | grep -E "^(mse:|>>>>>>>testing)"

  echo ""
  echo "========== Weather pred_len=${PRED_LEN} =========="

  # iTransformer
  python run.py --model iTransformer --model_id Weather_96_${PRED_LEN} \
    --data custom --root_path /home/chenshuai/Project/lxy/dataset/weather/ --data_path weather.csv \
    --pred_len ${PRED_LEN} --enc_in 21 --dec_in 21 --c_out 21 --c_in 21 \
    --batch_size 32 --des iTransformer_baseline --n_prototypes 32 \
    ${COMMON_ARGS} 2>&1 | grep -E "^(mse:|>>>>>>>testing)"

  # TFGNet
  python run.py --model TFGNet --model_id Weather_96_${PRED_LEN} \
    --data custom --root_path /home/chenshuai/Project/lxy/dataset/weather/ --data_path weather.csv \
    --pred_len ${PRED_LEN} --enc_in 21 --dec_in 21 --c_out 21 --c_in 21 \
    --batch_size 32 --des TFGNet_v1 --n_prototypes 32 \
    ${COMMON_ARGS} 2>&1 | grep -E "^(mse:|>>>>>>>testing)"

  echo ""
  echo "========== Electricity pred_len=${PRED_LEN} =========="

  # iTransformer
  python run.py --model iTransformer --model_id ECL_96_${PRED_LEN} \
    --data custom --root_path /home/chenshuai/Project/lxy/dataset/electricity/ --data_path electricity.csv \
    --pred_len ${PRED_LEN} --enc_in 321 --dec_in 321 --c_out 321 --c_in 321 \
    --batch_size 16 --des iTransformer_baseline --n_prototypes 32 \
    ${COMMON_ARGS} 2>&1 | grep -E "^(mse:|>>>>>>>testing)"

  # TFGNet
  python run.py --model TFGNet --model_id ECL_96_${PRED_LEN} \
    --data custom --root_path /home/chenshuai/Project/lxy/dataset/electricity/ --data_path electricity.csv \
    --pred_len ${PRED_LEN} --enc_in 321 --dec_in 321 --c_out 321 --c_in 321 \
    --batch_size 16 --des TFGNet_v1 --n_prototypes 32 \
    ${COMMON_ARGS} 2>&1 | grep -E "^(mse:|>>>>>>>testing)"
done

echo ""
echo "========== All Multi-Horizon Experiments Complete =========="
