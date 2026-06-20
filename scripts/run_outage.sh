#!/bin/bash
# Train TimeVLM-Outage (SRS + ConFu + AFF + UQ) on all 4 states x 3 pred_len settings
# Run from the TimeVLM-Outage/ directory:  bash scripts/run_outage.sh
set -e
cd "$(dirname "$0")/.."

# Override from command line: bash scripts/run_outage.sh /path/to/data 0
DATA_ROOT="${1:-/Users/shyannhou/Downloads/researchMay2026/outage_LLM}"
GPU="${2:-0}"

for STATE in california texas new_york florida; do
    DATA_FILE="${STATE}_outages_2025_15min.csv"

    # CA: StandardScaler + percentile clipping (wildfire spike causes instability)
    # TX/NY/FL: RobustScaler (dramatically better performance)
    if [ "${STATE}" = "california" ]; then
        SCALER="standard"
        CLIP="99.5"
    else
        SCALER="robust"
        CLIP="100.0"
    fi

    for PRED_LEN in 24 48 96; do
        echo "=========================================="
        echo "  State: ${STATE}   pred_len: ${PRED_LEN}   scaler: ${SCALER}"
        echo "=========================================="

        python run.py \
            --task_name long_term_forecast \
            --is_training 1 \
            --model_id "outage_${STATE}_pl${PRED_LEN}" \
            --model TimeVLM \
            --data outage \
            --root_path "${DATA_ROOT}" \
            --data_path "${DATA_FILE}" \
            --features S \
            --target customers_out \
            --freq t \
            --seq_len 96 \
            --label_len 48 \
            --pred_len "${PRED_LEN}" \
            --enc_in 1 \
            --dec_in 1 \
            --c_out 1 \
            --d_model 128 \
            --patch_len 16 \
            --stride 8 \
            --padding 8 \
            --dropout 0.1 \
            --batch_size 32 \
            --learning_rate 0.001 \
            --train_epochs 20 \
            --patience 5 \
            --vlm_type CLIP \
            --image_size 224 \
            --periodicity 96 \
            --use_spatial False \
            --use_topology False \
            --use_uq True \
            --confu_lambda 0.1 \
            --confu_embed_dim 128 \
            --srs_hidden_size 64 \
            --srs_alpha 2.0 \
            --aff_low_ratio 0.1 \
            --aff_high_ratio 0.3 \
            --scaler_type "${SCALER}" \
            --clip_percentile "${CLIP}" \
            --num_workers 4 \
            --gpu "${GPU}"
    done
done

echo "All experiments done."
