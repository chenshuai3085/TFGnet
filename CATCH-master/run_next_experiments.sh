#!/bin/bash
# Chain all Phase 14 experiments after Config A-C finishes
# Priority order: Config F/G (most promising) → v79 → v77/v78

echo "=== Phase 14 Experiment Chain ==="
echo "Start time: $(date)"

echo "Step 1: Config F/G (tuned recipe for v46)"
bash run_v46_recipeF.sh 2>&1 | tee v46_recipeF.log

echo "Step 2: v79 (residual correction architecture)"
bash run_v79_test.sh 2>&1 | tee v79_test.log

echo "Step 3: v77/v78 (affine RevIN + BatchNorm)"
bash run_v78_tuned.sh 2>&1 | tee v78_tuned.log

echo "=== ALL PHASE 14 EXPERIMENTS COMPLETE ==="
echo "End time: $(date)"
