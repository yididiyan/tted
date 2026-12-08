#!/bin/bash
# Olfaction: ranks 1 3 5 7 9, seeds 0-9, all models.
# Run from experiments/. usage: bash submit_olfaction.sh <tag>
mkdir -p logs
TAG=$1
DS="olfaction_nbins130 olfaction_pinene_nbins130.pkl"
VB="--ard_a 1e-6 --ard_b 1e-6"; NW="--ard_a 1 --ard_b 100"; TD="--ard_a 1 --ard_b 100"   # ARD prior per model, chosen on validation cells
COMMON="--iter 501 --m_iter 1 --print_every 5 --lr 0.01 --holdout random --observed_pct 0.70 --ard --no-fix_reference_index"
TT="--iter 501 --nonneg --warp --model tensortools --max_shift 0.5 --holdout random --observed_pct 0.70"
for rank in 1 3 5 7 9; do for seed in $(seq 0 9); do
  F="--seed $seed --rank $rank $COMMON"
  sbatch --parsable --job-name=olf_vbgcp    run.sbatch $TAG $DS -- $F --model vbgcp $VB
  sbatch --parsable --job-name=olf_nowarp   run.sbatch $TAG $DS -- $F --model tted --no-warp $NW
  sbatch --parsable --job-name=olf_shift    run.sbatch $TAG $DS -- $F --warping_func_type shift --model tted --max_shift 0.5 $TD
  sbatch --parsable --job-name=olf_kum      run.sbatch $TAG $DS -- $F --penalty --warping_func_type kumaraswamy --model tted $TD
  sbatch --parsable --job-name=olf_kumshift run.sbatch $TAG $DS -- $F --penalty --warping_func_type kumaraswamy+shift --model tted --max_shift 0.5 $TD
  sbatch --parsable --job-name=olf_tt       tt_run.sbatch $TAG olfaction_nbins130 olfaction_pinene_nbins130.pkl -- --seed $seed --rank $rank $TT
done; done
