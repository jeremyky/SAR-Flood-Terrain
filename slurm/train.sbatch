#!/bin/bash
# Usage: sbatch slurm/train.sbatch configs/base.yaml [key=value ...]
#SBATCH --job-name=floodseg
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|a40|a6000|b200|rtxpro6000   # V100 (sm_70) is not supported by the cu128 torch build
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/%u/floodseg/logs/%x-%j.out
# Add --account=<allocation> on the command line if your default allocation is not set.

set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
ENV=${FLOODSEG_ENV:-$HOME/.conda/envs/floodseg}; [ -d "$ENV" ] && conda activate "$ENV"   # else the active env
export HF_HOME=${HF_HOME:-/scratch/$USER/hf}   # TerraMind weights (model.arch=terramind)
[ -f pyproject.toml ] || { echo "run from the repository root (sbatch starts in the submit directory)" >&2; exit 1; }
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"   # this checkout's floodseg
python -m floodseg.train --config "$@"
