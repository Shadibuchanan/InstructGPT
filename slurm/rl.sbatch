#!/bin/bash
#SBATCH --job-name=igpt-rl
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/%x-%j.out
# Usage: sbatch slurm/rl.sbatch <arm> <seed> [key=value ...]
# Example: sbatch slurm/rl.sbatch rloo 1
# Every #SBATCH line above is an assumption until checked (docs/pace-ice.md, "Verify the limits").
# Resubmitting is safe: the run resumes from runs/<arm>-s<seed>/latest and exits at once if DONE exists.

ARM="$1"; SEED="$2"; shift 2
source slurm/env.sh

RUN_DIR="runs/${ARM}-s${SEED}"
"$PY" -m igpt.rl --config "configs/rl/${ARM}.yaml" --seed "$SEED" "$@" &
PID=$!
trap 'echo "walltime warning: asking run to checkpoint"; kill -USR1 "$PID"' USR1
set +e
wait "$PID"; STATUS=$?
if (( STATUS > 128 )); then wait "$PID"; STATUS=$?; fi
set -e

if [[ $STATUS -eq 0 && ! -f "$RUN_DIR/DONE" ]]; then
  echo "run not finished, resubmitting"
  sbatch slurm/rl.sbatch "$ARM" "$SEED" "$@"
fi
exit $STATUS
