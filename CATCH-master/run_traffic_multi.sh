#!/bin/bash
# Traffic multi-horizon experiments
COMMON_ARGS="--seq_len 96 --label_len 48 --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 512 --dropout 0.05 --learning_rate 0.0001 --lradj type2 --train_epochs 20 --patience 5 --gpu 0 --use_amp --auxi_lambda 0.0 --regular_lambda 0.0 --features M"

for PRED_LEN in 192 336 720; do
  echo ""
  echo "========== Traffic pred_len=${PRED_LEN} =========="

  python run.py --model iTransformer --model_id Traffic_96_${PRED_LEN} \
    --data custom --root_path /home/chenshuai/Project/lxy/dataset/traffic/ --data_path traffic.csv \
    --pred_len ${PRED_LEN} --enc_in 862 --dec_in 862 --c_out 862 --c_in 862 \
    --batch_size 16 --des iTransformer_baseline --n_prototypes 32 \
    ${COMMON_ARGS} 2>&1 | grep -E "^(mse:|>>>>>>>testing)"

  python run.py --model TFGNet --model_id Traffic_96_${PRED_LEN} \
    --data custom --root_path /home/chenshuai/Project/lxy/dataset/traffic/ --data_path traffic.csv \
    --pred_len ${PRED_LEN} --enc_in 862 --dec_in 862 --c_out 862 --c_in 862 \
    --batch_size 16 --des TFGNet_v1 --n_prototypes 32 \
    ${COMMON_ARGS} 2>&1 | grep -E "^(mse:|>>>>>>>testing)"
done

echo ""
echo "========== Traffic Multi-Horizon Complete =========="
