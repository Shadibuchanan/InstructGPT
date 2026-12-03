#!/bin/bash
#SBATCH --job-name=igpt-trl
#SBATCH --partition=ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%j.out
# Stages 1-2 and the DPO arm via the TRL CLI. TRL trainers resume from their own checkpoints.
# Usage: sbatch slurm/trl.sbatch sft|reward|dpo [extra trl args]
STAGE="$1"; shift
source slurm/env.sh
"$UV_PROJECT_ENVIRONMENT/bin/trl" "$STAGE" --config "configs/${STAGE}.yaml" "$@"
