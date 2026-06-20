#!/bin/bash
# Ablation study: W/o UQ, W/o Contrastive loss, W/o AFF (Multimodal fusion)
# 6 states × 3 ablations × 3 pred_len = 54 runs
# Run from TimeVLM-Outage/ directory:  bash scripts/run_ablation.sh
set -e
cd "$(dirname "$0")/.."

DATA_ROOT="${1:-/home/ADS/xhou023/outage_data}"
GPU="${2:-0}"

# args:
#   $1=STATE  $2=SL  $3=LL  $4=LR  $5=EP  $6=PAT
#   $7=TAG    $8=USE_UQ  $9=CONFU  $10=USE_AFF
run_ablation() {
  local STATE=$1
  local SL=$2 LL=$3 LR=$4 EP=$5 PAT=$6
  local TAG=$7 USE_UQ=$8 CONFU=$9 USE_AFF=${10}

  for PRED_LEN in 24 48 96; do
    echo "=================================================="
    echo "  $STATE | $TAG | pl=$PRED_LEN"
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

# ----- TX / NY / FL: original base (confu=0.1, sl=96, lr=0.001, ep=20) -----
for STATE in texas new_york florida; do
  run_ablation $STATE  96  48  0.001  20  5  nouq      False  0.1  True
  run_ablation $STATE  96  48  0.001  20  5  nocontra  True   0.0  True
  run_ablation $STATE  96  48  0.001  20  5  noaff     True   0.1  False
done

# ----- NC / GA: c0005 base (confu=0.005, sl=192, lr=0.0005, ep=30) -----
for STATE in north_carolina georgia; do
  run_ablation $STATE  192  96  0.0005  30  8  nouq      False  0.005  True
  run_ablation $STATE  192  96  0.0005  30  8  nocontra  True   0.0    True
  run_ablation $STATE  192  96  0.0005  30  8  noaff     True   0.005  False
done

# ----- LA: c001 base (confu=0.01, sl=192, lr=0.0005, ep=30) -----
run_ablation louisiana  192  96  0.0005  30  8  nouq      False  0.01  True
run_ablation louisiana  192  96  0.0005  30  8  nocontra  True   0.0   True
run_ablation louisiana  192  96  0.0005  30  8  noaff     True   0.01  False

echo "All ablation runs done."
