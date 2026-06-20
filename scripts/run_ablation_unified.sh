#!/bin/bash
# Ablation with UNIFIED config (confu=0.1, sl=96, lr=0.001, ep=20, pat=5)
# For NC/GA/LA only — TX/NY/FL already done with this config in earlier ablation run.
# 4 configs × 3 states × 3 pred_len = 36 runs
# Usage:  GPU=0 bash scripts/run_ablation_unified.sh
set -e
cd "$(dirname "$0")/.."
source scripts/_ablation_lib.sh

# Unified base: sl=96, lr=0.001, ep=20, patience=5, confu=0.1
for STATE in north_carolina georgia louisiana; do
  # Ours-uni (full model, unified config)
  run_ablation $STATE  96  48  0.001  20  5  oursuni   True   0.1  True
  # W/o UQ
  run_ablation $STATE  96  48  0.001  20  5  nouquni   False  0.1  True
  # W/o Contrastive
  run_ablation $STATE  96  48  0.001  20  5  noctruni  True   0.0  True
  # W/o AFF
  run_ablation $STATE  96  48  0.001  20  5  noaffuni  True   0.1  False
done

echo "Unified ablation done."
