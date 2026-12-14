#!/usr/bin/env bash
# Member 1: export the RTN W8A16 and W4A16 artifacts, then validate each in the
# pinned vLLM container. Submit with sbatch. One exclusive GH200
# node is reserved and billed although the work is CPU/I-O only (no GPU kernels).
#
# Expected I/O: reads ~216.5 GB per variant from capstor; writes ~112.5 GB (int8)
# + ~61.9 GB (int4) to ARTIFACT_ROOT (numbers from the 2026-12-01 --plan-only run).
#
# Submit from the code directory (a `git archive` of the reviewed commit):
#   cd "$SCRATCH/tmp/chonk-quantization/member1-src-<commit>"
#   sbatch --account="$SLURM_ACCOUNT" \
#     --export=ALL,PRODUCER_GIT_COMMIT=<commit>,SOURCE_MANIFEST=<json>,ARTIFACT_ROOT=<dir> \
#     experiments/chonk_quantization/member_1_quantization/export_job.sbatch
#
#SBATCH --job-name=cs433-member1-int-export
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=288
#SBATCH --exclusive
#SBATCH --mem=450G
#SBATCH --time=03:00:00
#SBATCH --output=member1-export-%j.out
#SBATCH --error=member1-export-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch; do not run on a login node}"
: "${PRODUCER_GIT_COMMIT:?Set the commit this code archive was made from}"
: "${SOURCE_MANIFEST:?Set the reviewed source artifact manifest (JSON)}"
: "${ARTIFACT_ROOT:?Set the directory that will hold the new artifact directories}"
VARIANTS="${VARIANTS:-int8 int4}"
WORKERS="${WORKERS:-22}"            # shards processed in parallel per variant
SAMPLES="${SAMPLES:-64}"            # quantized + copied tensors compared to source
PY="${PY:-$HOME/src/apertus2_experiments_cs433/.venv/bin/python}"
CONTAINER_EDF="${CONTAINER_EDF:-$HOME/src/apertus2_experiments_cs433/inference/vllm-apertus2.toml}"
SRC_DIR="$(pwd)"
M1="experiments/chonk_quantization/member_1_quantization"
# Default to the profile inside this code archive; the long-lived cluster checkout may predate team/.
LOADER_PROFILE="${LOADER_PROFILE:-$SRC_DIR/experiments/chonk_quantization/team/loader_profile.template.yaml}"

for path in "$SOURCE_MANIFEST" "$PY" "$CONTAINER_EDF" "$LOADER_PROFILE" "$M1/export_checkpoint.py"; do
    [[ -r "$path" ]] || { printf 'not readable: %s\n' "$path" >&2; exit 2; }
done
printf 'job=%s node=%s commit=%s variants=%s workers=%s\n' \
    "$SLURM_JOB_ID" "$(hostname)" "$PRODUCER_GIT_COMMIT" "$VARIANTS" "$WORKERS"
df -h "$ARTIFACT_ROOT" 2>/dev/null || df -h "$(dirname "$ARTIFACT_ROOT")"
mkdir -p "$ARTIFACT_ROOT"
export PRODUCER_GIT_COMMIT PYTHONDONTWRITEBYTECODE=1

artifact_id() {
    "$PY" -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["artifact_id"])' "$1"
}

# 1. Export all variants concurrently (I/O bound); fail if any export fails.
declare -A PIDS
for variant in $VARIANTS; do
    recipe="$M1/recipe.$variant.yaml"
    out="$ARTIFACT_ROOT/$(artifact_id "$recipe")"
    [[ ! -e "$out" ]] || { printf 'refusing to overwrite %s\n' "$out" >&2; exit 2; }
    ( /usr/bin/time -v "$PY" -m experiments.chonk_quantization.member_1_quantization.export_checkpoint \
        --source-manifest "$SOURCE_MANIFEST" --recipe "$recipe" \
        --output-dir "$out" --workers "$WORKERS" ) > "export-$variant-$SLURM_JOB_ID.log" 2>&1 &
    PIDS[$variant]=$!
done
status=0
for variant in $VARIANTS; do
    if wait "${PIDS[$variant]}"; then
        printf 'export %s: ok\n' "$variant"
    else
        printf 'export %s: FAILED (see export-%s-%s.log)\n' "$variant" "$variant" "$SLURM_JOB_ID" >&2
        status=1
    fi
done
[[ $status -eq 0 ]] || exit $status

# 2. Validate inside the pinned vLLM image so the compressed_tensors unpacker
#    cross-checks our packing. Reports go to a separate directory per artifact.
for variant in $VARIANTS; do
    out="$ARTIFACT_ROOT/$(artifact_id "$M1/recipe.$variant.yaml")"
    srun --ntasks=1 --overlap --network=disable_rdzv_get --environment="$CONTAINER_EDF" \
        env PYTHONPATH="$SRC_DIR" PYTHONDONTWRITEBYTECODE=1 \
        python -m experiments.chonk_quantization.member_1_quantization.validate_checkpoint \
            --artifact-manifest "$out/artifact.json" --loader-profile "$LOADER_PROFILE" \
            --output-dir "$out-validation-$SLURM_JOB_ID" --samples "$SAMPLES" \
        || status=1
done
du -sh "$ARTIFACT_ROOT"/*
exit $status
