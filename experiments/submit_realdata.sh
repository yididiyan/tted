#!/bin/bash
# Primate motor cortex, OFC, rat motor cortex (DATASETS="..." picks them): ranks 1 3 5 7 9, all models.
# Run from experiments/. usage: bash submit_realdata.sh <tag> <seed> [seed ...]
mkdir -p logs
TAG=$1; shift
SEEDS="$@"
FIX="--reference_index 0 --fix_reference_index"
COMMON="--iter 501 --m_iter 1 --print_every 5 --lr 0.01 --holdout random --observed_pct 0.70 --ard"
TT="--iter 501 --nonneg --warp --model tensortools --max_shift 0.5 --holdout random --observed_pct 0.70"
# dataset | data file | mem | VBGCP a b | no-warp a b | TTeD a b
SPECS=(
  "primate_motor_cortex primate_motor_cortex_10.pkl 8G 1 1 1 10 1 1"
  "ofc ofc2_100.pkl 16G 1 100 10 1 1 100"
  "rat_motor_cortex rat_motor_cortex_10.pkl 16G 1 100 1 10 1 10"
)
DATASETS=${DATASETS:-"primate_motor_cortex ofc rat_motor_cortex"}
for rank in 9 7 5 3 1; do for seed in $SEEDS; do for spec in "${SPECS[@]}"; do
  read DS FILE MEM va vb na nb ta tb <<< "$spec"
  [[ " $DATASETS " == *" $DS "* ]] || continue
  VB="--ard_a $va --ard_b $vb"; NW="--ard_a $na --ard_b $nb"; TD="--ard_a $ta --ard_b $tb"
  F="--seed $seed --rank $rank $COMMON"
  S="sbatch --parsable --mem=$MEM --cpus-per-task=6"
  [ -z "$ONLY_WARPED" ] && $S --job-name=${DS}_vbgcp    run.sbatch $TAG $DS $FILE $FIX -- $F --model vbgcp $VB
  [ -z "$ONLY_WARPED" ] && $S --job-name=${DS}_nowarp   run.sbatch $TAG $DS $FILE $FIX -- $F --model tted --no-warp $NW
  $S --job-name=${DS}_shift    run.sbatch $TAG $DS $FILE -- $F --no-fix_reference_index --warping_func_type shift --model tted --max_shift 0.5 $TD
  $S --job-name=${DS}_kum      run.sbatch $TAG $DS $FILE -- $F --no-fix_reference_index --penalty --warping_func_type kumaraswamy --model tted $TD
  $S --job-name=${DS}_kumshift run.sbatch $TAG $DS $FILE -- $F --no-fix_reference_index --penalty --warping_func_type kumaraswamy+shift --model tted --max_shift 0.5 $TD
  [ -z "$ONLY_WARPED" ] && $S --job-name=${DS}_tt       tt_run.sbatch $TAG $DS $FILE -- --seed $seed --rank $rank $TT
done; done; done
