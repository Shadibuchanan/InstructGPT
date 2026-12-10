#!/bin/bash
#SBATCH --job-name=igpt-eval
#SBATCH --partition=coc-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:1
#SBATCH --constraint=A100-80GB
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Usage: sbatch slurm/eval.sbatch <arm> <seed> [extra evaluate args]
# --prune deletes each scored checkpoint except the last, once the run is DONE.
ARM="$1"; SEED="$2"; shift 2
source slurm/env.sh
"$PY" -m igpt.evaluate --run "runs/${ARM}-s${SEED}" --prune "$@"
