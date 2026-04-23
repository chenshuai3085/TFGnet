#!/bin/bash
# v73: Multi-scale patch CNN + direct freq (no decomposition)
# v74: Fixed low-pass decomposition + overlapping patch CNN
# v75: xPatch-inspired CNN + EMA decomp + freq extrap

GPU=0

for VERSION in v73 v74 v75; do
    case $VERSION in
        v73) DESC="multiscale" ;;
        v74) DESC="fixeddecomp" ;;
        v75) DESC="xpatch" ;;
    esac

    echo "========== ${VERSION}: ${DESC} =========="
    for pred_len in 96 192 336 720; do
        echo "=== ETTh1 pred=${pred_len} ${VERSION} ==="
        python -u run.py \
            --is_training 1 \
            --root_path ./data/ \
            --data_path ETTh1.csv \
            --model_id ETTh1_336_${pred_len}_${VERSION}_${DESC} \
            --model TFGNet_${VERSION} \
            --data ETTh1 \
            --features M \
            --seq_len 336 \
            --label_len 168 \
            --pred_len ${pred_len} \
            --e_layers 2 \
            --d_model 64 \
            --d_ff 256 \
            --n_heads 24 \
            --dropout 0.1 \
            --batch_size 32 \
            --learning_rate 0.001 \
            --train_epochs 15 \
            --patience 3 \
            --lradj cosine \
            --loss ATAN_MAE \
            --use_amp \
            --des "${VERSION}_${DESC}" \
            --gpu ${GPU}
    done
    echo "--- ${VERSION} Results ---"
done

echo "=== FINAL SUMMARY ==="
echo "v46 baseline: 96=0.362, 192=0.402, 336=0.425, 720=0.436"
echo "xPatch target: 96=0.355, 192=0.381, 336=0.398, 720=0.446"
