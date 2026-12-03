#!/bin/bash
# Pre-download every model and dataset into HF_HOME on scratch, from a node with internet.
set -euo pipefail
SCRATCH_DIR="${SCRATCH_DIR:-$HOME/scratch}"
export HF_HOME="$SCRATCH_DIR/hf_cache"
export UV_CACHE_DIR="$SCRATCH_DIR/uv_cache"
export UV_PROJECT_ENVIRONMENT="$SCRATCH_DIR/igpt-venv"
for m in EleutherAI/pythia-14m trl-lib/pythia-1b-deduped-tldr-sft trl-lib/pythia-1b-deduped-tldr-rm trl-lib/pythia-6.9b-deduped-tldr-rm EleutherAI/pythia-1b-deduped; do
  uv run hf download "$m"
done
uv run python -c "
from datasets import load_dataset
for name in ['trl-lib/tldr', 'trl-lib/tldr-preference']:
    print(name, load_dataset(name))
"
du -sh "$HF_HOME"
