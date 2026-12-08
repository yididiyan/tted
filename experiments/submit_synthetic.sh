#!/bin/bash
# Synthetic rank sweep (warped and identity control): ranks 1 2 3 5 7 9, seeds 0-9, VBGCP and TTeD variants.
# Run from experiments/. usage: bash submit_synthetic.sh <tag>
mkdir -p logs
TAG=$1
COMMON="--iter 501 --m_iter 1 --print_every 5 --lr 0.01 --holdout random --observed_pct 0.70 --ard --ard_a 1e-6 --ard_b 1e-6"
for ds in synthetic_2_component synthetic_2_component_identity; do
  DS="$ds $ds.pkl --reference_index 0 --fix_reference_index"
  for rank in 1 2 3 5 7 9; do for seed in $(seq 0 9); do
    F="--seed $seed --rank $rank $COMMON"
    sbatch --parsable --job-name=${ds}_vbgcp    run.sbatch $TAG $DS -- $F --model vbgcp
    sbatch --parsable --job-name=${ds}_nowarp   run.sbatch $TAG $DS -- $F --model tted --no-warp
    sbatch --parsable --job-name=${ds}_kum      run.sbatch $TAG $DS -- $F --penalty --warping_func_type kumaraswamy --model tted
    sbatch --parsable --job-name=${ds}_shift    run.sbatch $TAG $DS -- $F --warping_func_type shift --model tted --max_shift 0.5
    sbatch --parsable --job-name=${ds}_kumshift run.sbatch $TAG $DS -- $F --penalty --warping_func_type kumaraswamy+shift --model tted --max_shift 0.5
  done; done
done
