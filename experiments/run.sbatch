#!/bin/bash
#SBATCH --job-name=run
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=1-06:00:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

# One run of python/examples/train_model.py. Submit from experiments/ (mkdir -p logs first).
# usage: sbatch run.sbatch <tag> <dataset> <data_file> [fixed args ...] -- [run flags ...]
#   tag         results go to ../../results/<dataset>/<tag>/<run flags>/
#   data_file   file name under ../../datasets/preprocessed/
#   fixed args  passed to train_model.py but left out of the results directory name

if [[ $# -lt 3 ]]; then
    echo "usage: sbatch run.sbatch <tag> <dataset> <data_file> [fixed args ...] -- [run flags ...]" >&2
    exit 1
fi

ROOT=$(cd "${SLURM_SUBMIT_DIR:-.}/.." && pwd) || exit 1
TAG=$1
DATASET=$2
DATA_FILE=$3
shift 3

FIXED_ARGS=()
while [[ $# -gt 0 && "$1" != "--" ]]; do
    FIXED_ARGS+=("$1")
    shift
done
[[ "$1" == "--" ]] && shift
EXTRA_ARGS="$@"

cd "$ROOT/python/examples" || exit 1
source "${TTED_ENV:-$ROOT/../tted_env}/bin/activate"
export PYTHONPATH="$ROOT/python:$ROOT/BayesNewton${PYTHONPATH:+:$PYTHONPATH}"
python -c "import vbgcp, bayesnewton; print(vbgcp.__file__, bayesnewton.__file__)"

DIR_NAME="${TAG}"
if [[ "$EXTRA_ARGS" != "" ]]; then
    FLAGS=$(echo "$EXTRA_ARGS" | tr ' ' '_' | tr -d '-' | tr '/' '_'| tr '.' '_')
    DIR_NAME="${DIR_NAME}/${FLAGS}"
    echo $FLAGS
fi

PYTHONUNBUFFERED=1 python train_model.py "${FIXED_ARGS[@]}" --dataset "$DATASET" --data_path "../../../datasets/preprocessed/$DATA_FILE" --output_dir ../../../results --prefix="$DIR_NAME" $EXTRA_ARGS
