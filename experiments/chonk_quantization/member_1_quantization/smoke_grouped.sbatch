#!/usr/bin/env bash
# Member 1: sequential vLLM load/generation smoke test of several grouped FP8/MXFP4
# artifacts on one node, with the BF16 benchmark server flags (DP=4 x EP,
# allgather_reducescatter, 4096 context, 8 sequences). Routed experts stay BF16 in
# the variants tested here, so the default MoE backend is triton, as for BF16.
# DEQUANT_VIEWS=<root> serves <root>/<variant> (from prepare_dequant_views.py) with
# the shim decoding its quantized tensors to BF16 on load, for groups vLLM cannot load.
# FP8_A16_SHIM=1 (default) loads vllm_shim/sitecustomize.py, which fixes a pinned-vLLM
# bug for weight-only block FP8 (see that file). A variant is skipped when less than MIN_LEFT_S seconds remain; rerun with the rest.
# Submit from a directory containing this repository's code:
#   sbatch --account=infra01 --export=ALL,ARTIFACT_ROOT=<root>/artifacts,VARIANTS="a-fp8 b-fp4" \
#     experiments/chonk_quantization/member_1_quantization/smoke_grouped.sbatch
#
#SBATCH --job-name=cs433-m1-smoke-grouped
#SBATCH --partition=debug
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=288
#SBATCH --exclusive
#SBATCH --mem=800G
#SBATCH --output=member1-smoke-grouped-%j.out
#SBATCH --error=member1-smoke-grouped-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch; do not run on a login node}"
: "${ARTIFACT_ROOT:?Set ARTIFACT_ROOT to the grouped artifacts directory}"
: "${VARIANTS:?Set VARIANTS to space-separated variant IDs}"
export SRC="$SLURM_SUBMIT_DIR" ARTIFACT_ROOT VARIANTS DEQUANT_VIEWS="${DEQUANT_VIEWS:-}"
export OUT_ROOT="$SCRATCH/tmp/chonk-quantization/smoke-grouped/$SLURM_JOB_ID"
export MOE_BACKEND="${MOE_BACKEND:-triton}" MIN_LEFT_S="${MIN_LEFT_S:-840}"
# Dequantizing ~20k routed-expert FP8 tensors on load exceeds vLLM's default 600 s engine-ready wait.
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-1800}"
export END_EPOCH=$(( $(date +%s) + $(squeue -j "$SLURM_JOB_ID" -h -o %L | awk -F'[-:]' '{n=NF; s=$n+60*$(n-1); if(n>2) s+=3600*$(n-2); if(n>3) s+=86400*$(n-3); print s}') ))
EDF="${CONTAINER_EDF:-$HOME/src/apertus2_experiments_cs433/inference/vllm-apertus2.toml}"
mkdir -p "$OUT_ROOT"

srun --ntasks=1 --gpus-per-node=4 --cpus-per-task=288 --kill-on-bad-exit=0 \
    --network=disable_rdzv_get --environment="$EDF" \
    --container-mounts="$ARTIFACT_ROOT:$ARTIFACT_ROOT,$OUT_ROOT:$OUT_ROOT,$SRC:$SRC${DEQUANT_VIEWS:+,$DEQUANT_VIEWS:$DEQUANT_VIEWS}" bash -c '
set -uo pipefail
python -c "import importlib.metadata as m, json; print(json.dumps({p: m.version(p) for p in (\"vllm\", \"torch\", \"compressed-tensors\")}))" > "$OUT_ROOT/versions.json"
for variant in $VARIANTS; do
    out="$OUT_ROOT/$variant"; mkdir -p "$out"
    left=$(( END_EPOCH - $(date +%s) ))
    if (( left < MIN_LEFT_S )); then
        echo "{\"variant\": \"$variant\", \"status\": \"skipped_time\"}"; echo skipped_time > "$out/status"; continue
    fi
    start=$(date +%s)
    shim_path=""
    [[ "${FP8_A16_SHIM:-1}" == 1 ]] && shim_path="$SRC/experiments/chonk_quantization/member_1_quantization/vllm_shim:"
    # setsid: the server and its workers get their own process group, killed below.
    model_dir="$ARTIFACT_ROOT/$variant/weights"; dequant_map=""
    if [[ -n "${DEQUANT_VIEWS:-}" && -f "$DEQUANT_VIEWS/$variant/member1-dequant-map.json" ]]; then
        model_dir="$DEQUANT_VIEWS/$variant"; dequant_map="$model_dir/member1-dequant-map.json"
    fi
    echo "$model_dir" > "$out/model_dir"
    CHONK_DEQUANT_MAP="$dequant_map" PYTHONPATH="$shim_path${PYTHONPATH:-}" setsid vllm serve "$model_dir" --host 127.0.0.1 --port 8000 \
        --tensor-parallel-size 1 --data-parallel-size 4 --data-parallel-size-local 4 \
        --served-model-name chonk --enable-expert-parallel \
        --all2all-backend allgather_reducescatter --dtype bfloat16 --trust-remote-code \
        --max-model-len 4096 --gpu-memory-utilization 0.90 --moe-backend "$MOE_BACKEND" \
        --max-num-seqs 8 --max-num-batched-tokens 512 > "$out/server.log" 2>&1 &
    server=$!
    PYTHONPATH="$SRC" timeout $(( left - 120 )) python -m experiments.chonk_quantization.member_1_quantization.smoke_client \
        --out "$out" --server-pid "$server" --deadline-s $(( left - 180 )) > "$out/client.log" 2>&1
    rc=$?
    grep -i -E "quantiz|compressed|kernel|machete|marlin|cutlass|fp8|mxfp4|member1-shim|Loading weights took|Model loading took|Error|Traceback" \
        "$out/server.log" | head -80 > "$out/server-highlights.log" || true
    kill -TERM -- "-$server" 2>/dev/null; sleep 20; kill -KILL -- "-$server" 2>/dev/null; wait "$server" 2>/dev/null
    for _ in $(seq 1 30); do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
        (( used < 2000 )) && break; sleep 5
    done
    if [[ $rc -eq 0 ]]; then status=passed; else status=failed; fi
    echo "$status" > "$out/status"
    echo "{\"variant\": \"$variant\", \"status\": \"$status\", \"rc\": $rc, \"seconds\": $(( $(date +%s) - start ))}"
done
'
echo "Results under $OUT_ROOT"
