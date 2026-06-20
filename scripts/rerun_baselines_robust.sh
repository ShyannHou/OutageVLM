#!/bin/bash
# Re-run TX/NY/FL baselines with RobustScaler for unified preprocessing.
# 11 baselines × 3 states × 3 pred_len = 99 runs
# Run from ICML25-TimeVLM directory:
#   GPU=0 bash ~/TimeVLM-Outage/scripts/rerun_baselines_robust.sh
# (script targets ICML25-TimeVLM/run.py, but lives in TimeVLM-Outage/scripts for convenience)
set -e

DATA_ROOT="${DATA_ROOT:-/home/ADS/xhou023/outage_data}"
GPU="${GPU:-0}"
RUNDIR="${RUNDIR:-$HOME/ICML25-TimeVLM}"

cd "$RUNDIR"

# Standard baselines (default args)
STD_MODELS="PatchTST TimesNet FEDformer Autoformer Stationary LightTS Informer Reformer iTransformer TimeVLM"

for STATE in texas new_york florida; do
  for MODEL in $STD_MODELS; do
    for PRED_LEN in 24 48 96; do
      echo "=================================================="
      echo "  $STATE | $MODEL | pl=$PRED_LEN  (RobustScaler)"
      echo "=================================================="
      python run.py \
        --task_name long_term_forecast --is_training 1 \
        --model_id "baseline_${STATE}_robust_${MODEL}_pl${PRED_LEN}" \
        --model ${MODEL} --data outage \
        --root_path "${DATA_ROOT}" \
        --data_path "${STATE}_outages_2025_15min.csv" \
        --features S --target customers_out --freq t \
        --seq_len 96 --label_len 48 --pred_len ${PRED_LEN} \
        --enc_in 1 --dec_in 1 --c_out 1 --d_model 128 \
        --scaler_type robust --clip_percentile 100.0 \
        --num_workers 4 --gpu ${GPU}
    done
  done

  # TimeMixer needs extra args
  for PRED_LEN in 24 48 96; do
    echo "=================================================="
    echo "  $STATE | TimeMixer | pl=$PRED_LEN  (RobustScaler)"
    echo "=================================================="
    python run.py \
      --task_name long_term_forecast --is_training 1 \
      --model_id "baseline_${STATE}_robust_TimeMixer_pl${PRED_LEN}" \
      --model TimeMixer --data outage \
      --root_path "${DATA_ROOT}" \
      --data_path "${STATE}_outages_2025_15min.csv" \
      --features S --target customers_out --freq t \
      --seq_len 96 --label_len 48 --pred_len ${PRED_LEN} \
      --enc_in 1 --dec_in 1 --c_out 1 \
      --d_model 128 \
      --e_layers 2 --d_layers 1 --d_ff 32 \
      --down_sampling_layers 3 --down_sampling_method avg --down_sampling_window 2 \
      --scaler_type robust --clip_percentile 100.0 \
      --num_workers 4 --gpu ${GPU}
  done
done

echo "Robust baseline re-run done."
