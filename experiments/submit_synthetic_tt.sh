#!/bin/bash
# Synthetic rank sweep, TimeShifted-TD.
# Run from experiments/. usage: bash submit_synthetic_tt.sh <tag>
mkdir -p logs
TAG=$1
TT="--iter 501 --nonneg --warp --model tensortools --max_shift 0.5 --holdout random --observed_pct 0.70"
for ds in synthetic_2_component synthetic_2_component_identity; do
  for rank in 1 2 3 5 7 9; do for seed in $(seq 0 9); do
    sbatch --parsable --job-name=${ds}_tt tt_run.sbatch $TAG $ds $ds.npy -- --seed $seed --rank $rank $TT
  done; done
done
