#!/bin/bash
# Usage: sbatch --account=<alloc> slurm/eval_prob_hist.sbatch <data_root> <name> <run dirs...>
#SBATCH --job-name=floodseg-probhist
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|a40|a6000|b200|rtxpro6000
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/%u/floodseg/logs/%x-%j.out

set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
ENV=${FLOODSEG_ENV:-$HOME/.conda/envs/floodseg}; [ -d "$ENV" ] && conda activate "$ENV"   # else the active env
export HF_HOME=${HF_HOME:-/scratch/$USER/hf}   # TerraMind weights (model.arch=terramind)
[ -f pyproject.toml ] || { echo "run from the repository root (sbatch starts in the submit directory)" >&2; exit 1; }
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"   # this checkout's floodseg
DATA=$1; NAME=$2; shift 2
python scripts/eval_prob_hist.py eval --data-root "$DATA" --name "$NAME" "$@"
echo "PROBHIST DONE"
