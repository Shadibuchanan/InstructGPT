#!/bin/bash
#SBATCH --job-name=igpt-eval
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Usage: sbatch slurm/eval.sbatch <arm> <seed> [extra evaluate args]
ARM="$1"; SEED="$2"; shift 2
source slurm/env.sh
"$PY" -m igpt.evaluate --run "runs/${ARM}-s${SEED}" "$@"
