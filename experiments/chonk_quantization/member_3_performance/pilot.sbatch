#!/usr/bin/env bash
#SBATCH --job-name=cs433-m3-pilot
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=288
#SBATCH --exclusive
#SBATCH --mem=800G
#SBATCH --time=01:30:00
#SBATCH --output=member3-pilot-%j.out
#SBATCH --error=member3-pilot-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Run within a Slurm allocation}"
: "${ARTIFACT_ROOT:?Set to the grouped artifacts directory}"
: "${SCRATCH:?Set to Clariden scratch}"
[[ "${CS433_BENCHMARK_APPROVED:-}" == 1 ]]

cd "$SLURM_SUBMIT_DIR"
if [[ -n "$(git status --porcelain -- . ':(exclude)member3-pilot-*.out' ':(exclude)member3-pilot-*.err')" ]]; then
    echo "Run the pilot from a clean, committed checkout" >&2
    exit 1
fi
export PILOT_GIT_COMMIT
PILOT_GIT_COMMIT="$(git rev-parse HEAD)"
module=experiments.chonk_quantization.member_3_performance.pilot
args=(--artifact-root "$ARTIFACT_ROOT")
if [[ -n "${CHONK_MEMBER3_NATIVE_PROFILE:-}" ]]; then
    args+=(--native-profile "$CHONK_MEMBER3_NATIVE_PROFILE")
fi
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    if (( $# > 0 )); then
        echo "Choose either the Slurm array or explicit variant arguments" >&2
        exit 1
    fi
    args+=(--matrix-index "$SLURM_ARRAY_TASK_ID")
elif (( $# > 0 )); then
    args+=(--variants "$@")
fi
edf="$PWD/inference/vllm-apertus2.toml"
out="$SCRATCH/tmp/chonk-quantization/member3-pilot/$SLURM_JOB_ID"
python3 -m "$module" "${args[@]}"
mkdir -p "$(dirname "$out")"
mkdir "$out"
printf 'Member 3 pilot results in %s\n' "$out"

unset PYTHONHOME VIRTUAL_ENV PYTHONPATH CONDA_PREFIX CHONK_DEQUANT_MAP
export NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost"
srun --ntasks=1 --gpus-per-node=4 --cpus-per-task=288 --kill-on-bad-exit=1 \
    --network=disable_rdzv_get --environment="$edf" \
    --container-mounts="$ARTIFACT_ROOT:$ARTIFACT_ROOT,$out:$out,$PWD:$PWD" \
    python -m "$module" "${args[@]}" --execute "$out"
