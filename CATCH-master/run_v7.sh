#!/bin/bash
# TFGNet v7 experiments
# Patch-Aligned Time-Frequency Network with Codebook and Reconstruction Alignment

COMMON_ARGS="--seq_len 96 --label_len 48 --d_model 256 --n_heads 4 --e_layers 2 --d_layers 1 --d_ff 256 --dropout 0.05 --learning_rate 0.0001 --lradj type2 --train_epochs 20 --patience 5 --gpu 0 --use_amp --auxi_lambda 0.0 --regular_lambda 0.0 --features M --patch_size 16 --patch_stride 8 --n_prototypes 64 --lambda_recon 0.1 --lambda_align 0.05 --lambda_vq 0.1"

echo "========== TFGNet v7: ETTh1 96 =========="
python run.py --model TFGNet_v7 --model_id ETTh1_96_96 \
  --data ETTh1 --root_path /home/chenshuai/Project/lxy/dataset/ETT-small/ --data_path ETTh1.csv \
  --pred_len 96 --enc_in 7 --dec_in 7 --c_out 7 --c_in 7 \
  --batch_size 32 --des TFGNet_v7_initial \
  ${COMMON_ARGS}

echo ""
echo "========== TFGNet v7: ETTm1 96 =========="
python run.py --model TFGNet_v7 --model_id ETTm1_96_96 \
  --data ETTm1 --root_path /home/chenshuai/Project/lxy/dataset/ETT-small/ --data_path ETTm1.csv \
  --pred_len 96 --enc_in 7 --dec_in 7 --c_out 7 --c_in 7 \
  --batch_size 32 --des TFGNet_v7_initial \
  ${COMMON_ARGS}

echo ""
echo "========== TFGNet v7: ETTh2 96 =========="
python run.py --model TFGNet_v7 --model_id ETTh2_96_96 \
  --data ETTh2 --root_path /home/chenshuai/Project/lxy/dataset/ETT-small/ --data_path ETTh2.csv \
  --pred_len 96 --enc_in 7 --dec_in 7 --c_out 7 --c_in 7 \
  --batch_size 32 --des TFGNet_v7_initial \
  ${COMMON_ARGS}

echo ""
echo "========== TFGNet v7: ETTm2 96 =========="
python run.py --model TFGNet_v7 --model_id ETTm2_96_96 \
  --data ETTm2 --root_path /home/chenshuai/Project/lxy/dataset/ETT-small/ --data_path ETTm2.csv \
  --pred_len 96 --enc_in 7 --dec_in 7 --c_out 7 --c_in 7 \
  --batch_size 32 --des TFGNet_v7_initial \
  ${COMMON_ARGS}

echo ""
echo "========== TFGNet v7: Weather 96 =========="
python run.py --model TFGNet_v7 --model_id Weather_96_96 \
  --data custom --root_path /home/chenshuai/Project/lxy/dataset/weather/ --data_path weather.csv \
  --pred_len 96 --enc_in 21 --dec_in 21 --c_out 21 --c_in 21 \
  --batch_size 32 --des TFGNet_v7_initial \
  ${COMMON_ARGS}

echo ""
echo "========== All v7 initial experiments complete =========="
