#!/bin/bash
# Wait for v46_recipe to finish, then run Config F/G and v77/v78 experiments
# This chains multiple experiment scripts together

echo "Starting Config F/G experiments..."
bash run_v46_recipeF.sh 2>&1 | tee v46_recipeF.log

echo "Starting v77/v78 experiments..."
bash run_v78_tuned.sh 2>&1 | tee v78_tuned.log

echo "ALL EXPERIMENTS COMPLETE"
