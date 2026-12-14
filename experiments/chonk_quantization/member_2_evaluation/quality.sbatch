#!/usr/bin/env bash
#SBATCH --job-name=cs433-chonk-quality
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=288
#SBATCH --exclusive
#SBATCH --mem=800G
#SBATCH --time=01:00:00
#SBATCH --output=chonk-quality-%A_%a.out
#SBATCH --error=chonk-quality-%A_%a.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch; do not run on a login node}"
: "${ARTIFACT_ROOT:?Set the grouped artifacts directory}"
: "${DEQUANT_VIEWS:?Set the grouped runtime-views directory}"
: "${QUALITY_CONFIG:?Set the frozen quality_config.json}"
: "${QUALITY_RESULTS:?Set the results directory for this corpus}"

src="$SLURM_SUBMIT_DIR"
quality_inputs="$(dirname "$QUALITY_CONFIG")"
mkdir -p "$QUALITY_RESULTS"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    variant=(--array-index "$SLURM_ARRAY_TASK_ID")
else
    variant=(--variant baseline-bf16)
fi
srun --ntasks=1 --gpus-per-node=4 --cpus-per-task=288 --kill-on-bad-exit=1 \
    --network=disable_rdzv_get --environment="$src/inference/vllm-apertus2.toml" \
    --container-mounts="$src:$src,$ARTIFACT_ROOT:$ARTIFACT_ROOT:ro,$DEQUANT_VIEWS:$DEQUANT_VIEWS:ro,$quality_inputs:$quality_inputs:ro,$QUALITY_RESULTS:$QUALITY_RESULTS" \
    env PYTHONPATH="$src" python -m experiments.chonk_quantization.member_2_evaluation.quality_matrix run \
    "${variant[@]}" --artifacts "$ARTIFACT_ROOT" --views "$DEQUANT_VIEWS" \
    --config "$QUALITY_CONFIG" --results "$QUALITY_RESULTS"
