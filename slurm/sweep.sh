#!/bin/bash
# Submit every arm x seed. Usage: bash slurm/sweep.sh "ppo rloo dr_grpo" "1 2 3"
set -euo pipefail
ARMS="${1:-ppo rloo dr_grpo}"; SEEDS="${2:-1 2 3}"
for arm in $ARMS; do for seed in $SEEDS; do
  sbatch --job-name="rl-${arm}-s${seed}" slurm/rl.sbatch "$arm" "$seed"
done; done
