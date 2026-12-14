#!/usr/bin/env bash
# Review-only plan. Does not render, submit, or use a GPU.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
uv run --locked python -m experiments.chonk_quantization.workflow plan \
    --config experiments/chonk_quantization/configs/baseline.yaml "$@"
