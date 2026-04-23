#!/bin/bash
# v67: v46 + SpectralDropout only (no skip, dropout on ReIm path only)
# v68: v46 + Adaptive d_hidden + SpectralDropout (p=0.15)
# v69: FilterNet-inspired frequency filter + time projection (replaces ReIm)
# v70: Same-grid ReIm MLP + time projection (replaces cross-grid ReIm)

GPU=0

for VERSION in v67 v68 v69 v70; do
    case $VERSION in
        v67) DESC="specdrop" ;;
        v68) DESC="adaptive" ;;
        v69) DESC="filternet" ;;
        v70) DESC="samegrid" ;;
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
    for pred_len in 96 192 336 720; do
        result=$(ls -d checkpoints/ETTh1_336_${pred_len}_${VERSION}_${DESC}_TFGNet_${VERSION}_* 2>/dev/null | head -1)
        if [ -n "$result" ]; then
            echo "  pred=${pred_len}: $(grep -o 'mse:[0-9.]*' <<< "$(cat /dev/null)" 2>/dev/null)"
        fi
    done
done

echo "=== FINAL SUMMARY ==="
for VERSION in v67 v68 v69 v70; do
    echo "--- ${VERSION} ---"
done
