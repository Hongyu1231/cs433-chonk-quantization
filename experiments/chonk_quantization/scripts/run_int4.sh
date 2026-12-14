#!/usr/bin/env bash
# Candidate plan; integer adapter remains blocked pending compatibility checks.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
uv run --locked python -m experiments.chonk_quantization.workflow plan \
    --config experiments/chonk_quantization/configs/int4.yaml "$@"
