#!/bin/bash
# Ablation group 3: LA (c001 base config)
# 1 state × 3 ablations × 3 pred_len = 9 runs
# Usage:  GPU=2 bash scripts/run_ablation_group3.sh
set -e
cd "$(dirname "$0")/.."
source scripts/_ablation_lib.sh

run_ablation louisiana  192  96  0.0005  30  8  nouq      False  0.01  True
run_ablation louisiana  192  96  0.0005  30  8  nocontra  True   0.0   True
run_ablation louisiana  192  96  0.0005  30  8  noaff     True   0.01  False

echo "Group 3 done."
