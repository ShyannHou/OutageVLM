#!/bin/bash
# Shared helper for ablation scripts.

DATA_ROOT="${DATA_ROOT:-/home/ADS/xhou023/outage_data}"
GPU="${GPU:-0}"

# args:
#   $1=STATE  $2=SL  $3=LL  $4=LR  $5=EP  $6=PAT
#   $7=TAG    $8=USE_UQ  $9=CONFU  $10=USE_AFF
run_ablation() {
  local STATE=$1
  local SL=$2 LL=$3 LR=$4 EP=$5 PAT=$6
  local TAG=$7 USE_UQ=$8 CONFU=$9 USE_AFF=${10}

  for PRED_LEN in 24 48 96; do
    echo "=================================================="
    echo "  $STATE | $TAG | pl=$PRED_LEN | GPU=$GPU"
    echo "  use_uq=$USE_UQ  confu_lambda=$CONFU  use_aff=$USE_AFF"
    echo "=================================================="

    python run.py \
      --task_name long_term_forecast --is_training 1 \
      --model_id "ablation_${STATE}_${TAG}_pl${PRED_LEN}" \
      --model TimeVLM --data outage \
      --root_path "${DATA_ROOT}" \
      --data_path "${STATE}_outages_2025_15min.csv" \
      --features S --target customers_out --freq t \
      --seq_len ${SL} --label_len ${LL} --pred_len ${PRED_LEN} \
      --enc_in 1 --dec_in 1 --c_out 1 \
      --d_model 128 --patch_len 16 --stride 8 --padding 8 \
      --dropout 0.1 --batch_size 32 \
      --learning_rate ${LR} --train_epochs ${EP} --patience ${PAT} \
      --vlm_type CLIP --image_size 224 --periodicity 96 \
      --use_spatial False --use_topology False \
      --use_uq ${USE_UQ} \
      --confu_lambda ${CONFU} \
      --use_aff ${USE_AFF} \
      --confu_embed_dim 128 \
      --srs_hidden_size 64 --srs_alpha 2.0 \
      --aff_low_ratio 0.1 --aff_high_ratio 0.3 \
      --scaler_type robust --clip_percentile 100.0 \
      --num_workers 4 --gpu ${GPU}
  done
}
