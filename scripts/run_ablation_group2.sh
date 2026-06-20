#!/bin/bash
# Ablation group 2: NC / GA (c0005 base config)
# 2 states × 3 ablations × 3 pred_len = 18 runs
# Usage:  GPU=1 bash scripts/run_ablation_group2.sh
set -e
cd "$(dirname "$0")/.."
source scripts/_ablation_lib.sh

for STATE in north_carolina georgia; do
  run_ablation $STATE  192  96  0.0005  30  8  nouq      False  0.005  True
  run_ablation $STATE  192  96  0.0005  30  8  nocontra  True   0.0    True
  run_ablation $STATE  192  96  0.0005  30  8  noaff     True   0.005  False
done

echo "Group 2 done."
