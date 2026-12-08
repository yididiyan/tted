#!/bin/bash
# State-space vs batch-GP TTeD timing on the warped synthetic data, all jobs on one node, log lines timestamped.
# Run from experiments/. usage: bash submit_runtime.sh <node> [time limit]
# then: python ../paper/runtime_per_iter.py runtime.md logs/rt_*.out
set -e
[ -n "$1" ] || { echo "usage: $0 <node> [time limit]" >&2; exit 1; }
ROOT=$(cd .. && pwd)
mkdir -p logs
for R in 1 3 5 7 9; do for gp in kalman batch; do
  mem=8G; [ $gp = batch ] && mem=32G
  sbatch --job-name=rt_${gp}_r$R --nodelist=$1 --cpus-per-task=4 --mem=$mem --time=${2:-08:00:00} \
    --output=logs/%x.%j.out --error=logs/%x.%j.err <<EOT
#!/bin/bash
set -o pipefail
cd $ROOT/python/examples
source ${TTED_ENV:-$ROOT/../tted_env}/bin/activate
export PYTHONPATH=$ROOT/python:$ROOT/BayesNewton
PYTHONUNBUFFERED=1 python train_model.py --reference_index 0 --fix_reference_index --dataset synthetic_2_component \
  --data_path ../../../datasets/preprocessed/synthetic_2_component.pkl --output_dir ../../../results/runtime_synthetic --prefix=rank_${R}_$gp \
  --seed 0 --rank $R --iter 501 --m_iter 1 --print_every 1 --lr 0.01 --holdout random --observed_pct 0.70 --ard --ard_a 1e-6 --ard_b 1e-6 \
  --staged_start 0 0 --penalty --warping_func_type kumaraswamy+shift --model tted --max_shift 0.5 --gp_inference $gp \
  | while IFS= read -r line; do printf '%s %s\n' "\$(date +%s.%N)" "\$line"; done
EOT
done; done
