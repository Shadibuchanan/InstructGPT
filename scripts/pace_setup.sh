#!/bin/bash
# One-time setup on a PACE-ICE login node. Idempotent: rerunning only refreshes things.
# Usage: bash scripts/pace_setup.sh
set -euo pipefail
SCRATCH_DIR="${SCRATCH_DIR:-$HOME/scratch}"
export UV_CACHE_DIR="$SCRATCH_DIR/uv_cache"
export UV_PROJECT_ENVIRONMENT="$SCRATCH_DIR/igpt-venv"

module load uv 2>/dev/null || command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
echo "env ready at $UV_PROJECT_ENVIRONMENT"
bash scripts/download_assets.sh
