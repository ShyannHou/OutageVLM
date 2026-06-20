#!/bin/bash
# Diagnostic experiments on Texas only (3 pred_len x 3 configs = 9 experiments)
# Usage: bash scripts/run_diag.sh /path/to/outage_data GPU_ID
set -e
cd "$(dirname "$0")/.."

DATA_ROOT="${1:-/home/ADS/xhou023/outage_data}"
GPU="${2:-0}"

COMMON="--task_name long_term_forecast --is_training 1
        --model TimeVLM --data outage
        --root_path ${DATA_ROOT} --data_path texas_outages_2025_15min.csv
        --features S --target customers_out --freq t
        --seq_len 96 --label_len 48
        --enc_in 1 --dec_in 1 --c_out 1 --d_model 128
        --patch_len 16 --stride 8 --padding 8 --dropout 0.1
        --batch_size 32 --learning_rate 0.001
        --train_epochs 20 --patience 5
        --vlm_type CLIP --image_size 224 --periodicity 96
        --use_spatial False --use_topology False
        --srs_hidden_size 64 --srs_alpha 2.0
        --aff_low_ratio 0.1 --aff_high_ratio 0.3
        --num_workers 4 --gpu ${GPU}"

for PRED_LEN in 24 48 96; do

    # Diag-A: fixed mu_head + ConFu on (confu_lambda=0.1)
    # Tests: does fixing mu_head alone improve things?
    echo "=== Diag-A pl=${PRED_LEN}: fixed-mu + ConFu ==="
    python run.py $COMMON \
        --model_id "diagA_texas_pl${PRED_LEN}" \
        --pred_len ${PRED_LEN} \
        --use_uq True --confu_lambda 0.1

    # Diag-B: fixed mu_head + ConFu off (confu_lambda=0)
    # Tests: does removing ConFu help on top of mu fix?
    echo "=== Diag-B pl=${PRED_LEN}: fixed-mu + no ConFu ==="
    python run.py $COMMON \
        --model_id "diagB_texas_pl${PRED_LEN}" \
        --pred_len ${PRED_LEN} \
        --use_uq True --confu_lambda 0.0

    # Diag-C: no UQ, no ConFu (pure SRS + AFF only)
    # Tests: is SRS+AFF alone competitive?
    echo "=== Diag-C pl=${PRED_LEN}: no UQ + no ConFu ==="
    python run.py $COMMON \
        --model_id "diagC_texas_pl${PRED_LEN}" \
        --pred_len ${PRED_LEN} \
        --use_uq False --confu_lambda 0.0

done

echo "Diagnostics done. Check result_long_term_forecast.txt"
