#!/bin/bash
# Verification re-runs for missing/inconsistent results
# Run after Traffic 720 completes

COMMON_ARGS="--seq_len 96 --label_len 48 --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 512 --dropout 0.05 --learning_rate 0.0001 --lradj type2 --train_epochs 20 --patience 5 --gpu 0 --use_amp --auxi_lambda 0.0 --regular_lambda 0.0 --features M"

echo "========== Verification: iTransformer ETTh1 96 =========="
python run.py --model iTransformer --model_id verify_ETTh1_96_96 \
  --data ETTh1 --root_path /home/chenshuai/Project/lxy/dataset/ETT-small/ --data_path ETTh1.csv \
  --pred_len 96 --enc_in 7 --dec_in 7 --c_out 7 --c_in 7 \
  --batch_size 32 --des iTransformer_verify --n_prototypes 32 \
  ${COMMON_ARGS}

echo ""
echo "========== Verification: TFGNet v1 ETTh2 96 =========="
python run.py --model TFGNet --model_id verify_ETTh2_96_96 \
  --data ETTh2 --root_path /home/chenshuai/Project/lxy/dataset/ETT-small/ --data_path ETTh2.csv \
  --pred_len 96 --enc_in 7 --dec_in 7 --c_out 7 --c_in 7 \
  --batch_size 32 --des TFGNet_v1_verify --n_prototypes 32 \
  ${COMMON_ARGS}

echo ""
echo "========== Verification: iTransformer Traffic 720 =========="
python run.py --model iTransformer --model_id verify_Traffic_96_720 \
  --data custom --root_path /home/chenshuai/Project/lxy/dataset/traffic/ --data_path traffic.csv \
  --pred_len 720 --enc_in 862 --dec_in 862 --c_out 862 --c_in 862 \
  --batch_size 16 --des iTransformer_verify --n_prototypes 32 \
  ${COMMON_ARGS}

echo ""
echo "========== Verification Complete =========="
