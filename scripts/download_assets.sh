#!/bin/bash
# Pre-download every model and dataset into HF_HOME on scratch, from a node with internet.
set -euo pipefail
SCRATCH_DIR="${SCRATCH_DIR:-$HOME/scratch}"
export HF_HOME="$SCRATCH_DIR/hf_cache"
export UV_CACHE_DIR="$SCRATCH_DIR/uv_cache"
export UV_PROJECT_ENVIRONMENT="$SCRATCH_DIR/igpt-venv"
# Each repo ships some weights twice (.bin and .safetensors), so fetch one complete copy only.
# The 6.9B RM has just 1 of 3 safetensors shards, so it must load from its .bin shards.
uv run hf download EleutherAI/pythia-14m --exclude "*.bin" --exclude "*.pt"
uv run hf download EleutherAI/pythia-1b-deduped --exclude "*.bin"
uv run hf download trl-lib/pythia-1b-deduped-tldr-sft --exclude "*.bin"
uv run hf download trl-lib/pythia-1b-deduped-tldr-rm
uv run hf download trl-lib/pythia-6.9b-deduped-tldr-rm --exclude "*.safetensors"
uv run python -c "
from datasets import load_dataset
for name in ['trl-lib/tldr', 'trl-lib/tldr-preference']:
    print(name, load_dataset(name))
"
du -sh "$HF_HOME"
