#!/bin/bash
# Ablation group 1: TX / NY / FL (original base config)
# 3 states × 3 ablations × 3 pred_len = 27 runs
# Usage:  GPU=0 bash scripts/run_ablation_group1.sh
set -e
cd "$(dirname "$0")/.."
source scripts/_ablation_lib.sh

for STATE in texas new_york florida; do
  run_ablation $STATE  96  48  0.001  20  5  nouq      False  0.1  True
  run_ablation $STATE  96  48  0.001  20  5  nocontra  True   0.0  True
  run_ablation $STATE  96  48  0.001  20  5  noaff     True   0.1  False
done

echo "Group 1 done."
