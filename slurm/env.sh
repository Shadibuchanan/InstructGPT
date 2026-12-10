#!/bin/bash
# Sourced by every sbatch script. Edit the VERIFY lines once, after checking them on the cluster (docs/pace-ice.md).
set -euo pipefail

export SCRATCH_DIR="${SCRATCH_DIR:-$HOME/scratch}"            # VERIFY: ls -la ~/scratch
export HF_HOME="$SCRATCH_DIR/hf_cache"
export UV_CACHE_DIR="$SCRATCH_DIR/uv_cache"
export UV_PROJECT_ENVIRONMENT="$SCRATCH_DIR/igpt-venv"
export WANDB_DIR="$SCRATCH_DIR/wandb"
export WANDB_MODE="${WANDB_MODE:-offline}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"                   # compute nodes may lack internet; assets come from scripts/download_assets.sh
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"  # the KV cache grows one token at a time and fragments the default allocator
export RUNS_DIR="$SCRATCH_DIR/igpt-runs"
# Call the venv directly, not through `uv run`, so SIGUSR1 reaches the Python process.
export PY="$UV_PROJECT_ENVIRONMENT/bin/python"

module load uv 2>/dev/null || true                             # VERIFY: module avail uv
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs "$RUNS_DIR"
ln -sfn "$RUNS_DIR" runs
