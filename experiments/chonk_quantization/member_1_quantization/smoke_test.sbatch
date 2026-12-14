#!/usr/bin/env bash
# Member 1 + Member 3: one-node load/generation smoke test of one HF checkpoint in the
# pinned vLLM image, using the benchmarked server flags (DP=4 x EP, all2all
# allgather_reducescatter, triton MoE backend, 4096 context, 8 sequences).
# Submit from the code-archive directory:
#   sbatch --account="$SLURM_ACCOUNT" --export=ALL,VARIANT=int8,MODEL_DIR=<artifact>/weights \
#     experiments/chonk_quantization/member_1_quantization/smoke_test.sbatch
#
#SBATCH --job-name=cs433-m1-smoke
#SBATCH --partition=debug
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=288
#SBATCH --exclusive
#SBATCH --mem=800G
#SBATCH --output=member1-smoke-%j.out
#SBATCH --error=member1-smoke-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch; do not run on a login node}"
: "${VARIANT:?Set VARIANT (bf16, int8, int4)}"
: "${MODEL_DIR:?Set MODEL_DIR to the HF weights directory}"
export SRC="$SLURM_SUBMIT_DIR"
export OUT="$SCRATCH/tmp/chonk-quantization/smoke/$VARIANT-$SLURM_JOB_ID"
export MOE_BACKEND="${MOE_BACKEND:-triton}"
EDF="${CONTAINER_EDF:-$HOME/src/apertus2_experiments_cs433/inference/vllm-apertus2.toml}"
mkdir -p "$OUT"
export VARIANT MODEL_DIR

srun --ntasks=1 --gpus-per-node=4 --cpus-per-task=288 --kill-on-bad-exit=1 \
    --network=disable_rdzv_get --environment="$EDF" bash -c '
set -uo pipefail
python -c "import importlib.metadata as m, json; print(json.dumps({p: m.version(p) for p in (\"vllm\", \"torch\", \"compressed-tensors\")}))" > "$OUT/versions.json"
vllm serve "$MODEL_DIR" --host 127.0.0.1 --port 8000 \
    --tensor-parallel-size 1 --data-parallel-size 4 --data-parallel-size-local 4 \
    --served-model-name chonk --enable-expert-parallel \
    --all2all-backend allgather_reducescatter --dtype bfloat16 --trust-remote-code \
    --max-model-len 4096 --gpu-memory-utilization 0.90 --moe-backend "$MOE_BACKEND" \
    --max-num-seqs 8 --max-num-batched-tokens 512 > "$OUT/server.log" 2>&1 &
server=$!
PYTHONPATH="$SRC" python -m experiments.chonk_quantization.member_1_quantization.smoke_client \
    --out "$OUT" --server-pid "$server"
rc=$?
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv > "$OUT/gpu-memory.csv" || true
grep -i -E "quantiz|compressed|marlin|wna16|moe.*method|Loading weights took|Model loading took|memory" "$OUT/server.log" | head -60 > "$OUT/server-highlights.log" || true
kill "$server" 2>/dev/null; wait "$server" 2>/dev/null
exit $rc
'
