#!/bin/bash
# Run all baselines on outage data using ICML25-TimeVLM repo
# Usage: bash run_baselines.sh /path/to/outage_data /path/to/ICML25-TimeVLM GPU_ID
# Example: bash run_baselines.sh /home/ADS/xhou023/outage_data /home/ADS/xhou023/ICML25-TimeVLM 0
set -e

DATA_ROOT="${1:-/home/ADS/xhou023/outage_data}"
REPO="${2:-/home/ADS/xhou023/ICML25-TimeVLM}"
GPU="${3:-0}"

cd "$REPO"

for STATE in california texas new_york florida; do
    DATA_FILE="${STATE}_outages_2025_15min.csv"

    for PRED_LEN in 24 48 96; do
        echo "=========================================="
        echo "  State: ${STATE}   pred_len: ${PRED_LEN}"
        echo "=========================================="

        COMMON="--task_name long_term_forecast --is_training 1
                --data outage --root_path ${DATA_ROOT} --data_path ${DATA_FILE}
                --features S --target customers_out --freq t
                --seq_len 96 --label_len 48 --pred_len ${PRED_LEN}
                --enc_in 1 --dec_in 1 --c_out 1
                --dropout 0.1 --batch_size 32 --learning_rate 0.001
                --train_epochs 20 --patience 5
                --num_workers 4 --gpu ${GPU}"

        # DLinear
        python run.py $COMMON \
            --model_id "baseline_${STATE}_pl${PRED_LEN}" \
            --model DLinear --d_model 128 --d_ff 256

        # PatchTST
        python run.py $COMMON \
            --model_id "baseline_${STATE}_pl${PRED_LEN}" \
            --model PatchTST --d_model 128 --n_heads 8 --e_layers 3 \
            --d_ff 256 --patch_len 16 --stride 8

        # TimesNet
        python run.py $COMMON \
            --model_id "baseline_${STATE}_pl${PRED_LEN}" \
            --model TimesNet --d_model 64 --d_ff 64 --top_k 5 \
            --num_kernels 6 --e_layers 2

        # FEDformer
        python run.py $COMMON \
            --model_id "baseline_${STATE}_pl${PRED_LEN}" \
            --model FEDformer --d_model 128 --n_heads 8 \
            --e_layers 2 --d_layers 1 --d_ff 256

        # Autoformer
        python run.py $COMMON \
            --model_id "baseline_${STATE}_pl${PRED_LEN}" \
            --model Autoformer --d_model 128 --n_heads 8 \
            --e_layers 2 --d_layers 1 --d_ff 256 --moving_avg 25

        # Stationary (Nonstationary Transformer)
        python run.py $COMMON \
            --model_id "baseline_${STATE}_pl${PRED_LEN}" \
            --model Stationary --d_model 128 --n_heads 8 \
            --e_layers 2 --d_layers 1 --d_ff 256 \
            --p_hidden_dims 128 128 --p_hidden_layers 2

        # LightTS
        python run.py $COMMON \
            --model_id "baseline_${STATE}_pl${PRED_LEN}" \
            --model LightTS --d_model 128 --d_ff 256

        # Informer
        python run.py $COMMON \
            --model_id "baseline_${STATE}_pl${PRED_LEN}" \
            --model Informer --d_model 128 --n_heads 8 \
            --e_layers 2 --d_layers 1 --d_ff 256

        # Reformer
        python run.py $COMMON \
            --model_id "baseline_${STATE}_pl${PRED_LEN}" \
            --model Reformer --d_model 128 --n_heads 8 \
            --e_layers 2 --d_layers 1 --d_ff 256

        # iTransformer
        python run.py $COMMON \
            --model_id "baseline_${STATE}_pl${PRED_LEN}" \
            --model iTransformer --d_model 128 --n_heads 8 \
            --e_layers 3 --d_ff 256

        # TimeMixer
        python run.py $COMMON \
            --model_id "baseline_${STATE}_pl${PRED_LEN}" \
            --model TimeMixer --d_model 128 --d_ff 256 \
            --down_sampling_layers 3 --down_sampling_window 2 \
            --down_sampling_method avg

        # Time-VLM (original, no SRS/ConFu/AFF)
        python run.py $COMMON \
            --model_id "baseline_${STATE}_pl${PRED_LEN}" \
            --model TimeVLM --d_model 128 \
            --patch_len 16 --stride 8 --padding 8 \
            --vlm_type CLIP --image_size 224 --periodicity 96 \
            --use_spatial False --use_topology False

    done
done

echo "All baselines done."
