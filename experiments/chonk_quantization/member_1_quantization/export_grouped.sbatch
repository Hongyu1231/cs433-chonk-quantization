#!/usr/bin/env bash
# Member 1 only: 37 artifacts (BF16 baseline + 18 groups x FP8/MXFP4).
# CPU/I-O work on one exclusive GH200 node; no 120B model/GPU kernel is loaded.
# Check the header-only plan before submitting; the node is billed for the full job.
# Source and output must be reviewed; the bank/artifacts must share a filesystem.
#
# sbatch --account=infra01 --export=ALL,SOURCE_MANIFEST=<json>,EXPORT_ROOT=<new-root>,SOURCE_ARCHIVE=<tar.gz>,PRODUCER_GIT_COMMIT=<commit>,SOURCE_SNAPSHOT_SHA256=<archive-sha> \
#   experiments/chonk_quantization/member_1_quantization/export_grouped.sbatch
#SBATCH --job-name=cs433-m1-float-export
#SBATCH --partition=preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=288
#SBATCH --exclusive
#SBATCH --mem=450G
#SBATCH --time=02:00:00
#SBATCH --output=member1-float-export-%j.out
#SBATCH --error=member1-float-export-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch; do not run on a login node}"
: "${SOURCE_MANIFEST:?Set the reviewed HF BF16 source manifest}"
: "${EXPORT_ROOT:?Set the reviewed grouped-export output root}"
: "${PRODUCER_GIT_COMMIT:?Set the reviewed source commit}"
: "${SOURCE_SNAPSHOT_SHA256:?Set the uploaded code archive SHA256}"
: "${SOURCE_ARCHIVE:?Set the uploaded git archive path}"
PY="${PY:-$HOME/src/apertus2_experiments_cs433/.venv/bin/python}"
EDF="${CONTAINER_EDF:-$SLURM_SUBMIT_DIR/inference/vllm-apertus2.toml}"
WORKERS="${WORKERS:-16}"
SAMPLES="${SAMPLES:-16}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$SLURM_SUBMIT_DIR${PYTHONPATH:+:$PYTHONPATH}"
cd "$SLURM_SUBMIT_DIR"
[[ -r "$SOURCE_MANIFEST" && -r "$SOURCE_ARCHIVE" && -x "$PY" && -r "$EDF" ]] || { printf 'Missing source, archive, Python, or EDF\n' >&2; exit 2; }
mkdir -p "$EXPORT_ROOT"
printf 'job=%s node=%s commit=%s workers=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$PRODUCER_GIT_COMMIT" "$WORKERS"

# Verify the supplied archive, its Git commit annotation, and extracted files.
"$PY" - "$SOURCE_ARCHIVE" "$SLURM_SUBMIT_DIR" <<'PY'
import hashlib, os, sys, tarfile
from pathlib import Path
archive, workspace = Path(sys.argv[1]), Path(sys.argv[2]).resolve()
if hashlib.file_digest(archive.open('rb'), 'sha256').hexdigest() != os.environ['SOURCE_SNAPSHOT_SHA256']:
    raise SystemExit('Source archive hash mismatch')
with tarfile.open(archive, 'r:gz') as bundle:
    if bundle.pax_headers.get('comment') != os.environ['PRODUCER_GIT_COMMIT']:
        raise SystemExit('Git archive commit mismatch')
    for member in bundle.getmembers():
        if not member.isfile():
            continue
        path = (workspace / member.name).resolve()
        if not path.is_relative_to(workspace) or not path.is_file():
            raise SystemExit(f'Missing/unsafe source file: {member.name}')
        with path.open('rb') as actual, bundle.extractfile(member) as expected:
            if hashlib.file_digest(actual, 'sha256').digest() != hashlib.file_digest(expected, 'sha256').digest():
                raise SystemExit(f'Source file differs from reviewed archive: {member.name}')
print('Source archive and extracted code verified')
PY

# A tiny CPU check in the exact container must pass before hundreds of GB are written.
srun --ntasks=1 --overlap --network=disable_rdzv_get --environment="$EDF" \
    --container-mounts="$SLURM_SUBMIT_DIR:$SLURM_SUBMIT_DIR,$EXPORT_ROOT:$EXPORT_ROOT" \
    env PYTHONPATH="$SLURM_SUBMIT_DIR" PYTHONDONTWRITEBYTECODE=1 \
    python -m experiments.chonk_quantization.member_1_quantization.check_float_runtime \
        --output "$EXPORT_ROOT/framework-check-$SLURM_JOB_ID.json"

"$PY" -m experiments.chonk_quantization.member_1_quantization.export_grouped plan \
    --source-manifest "$SOURCE_MANIFEST" --output-dir "$EXPORT_ROOT/plan-$SLURM_JOB_ID"
"$PY" - "$EXPORT_ROOT/plan-$SLURM_JOB_ID/export-plan.json" "$EXPORT_ROOT" "$SOURCE_MANIFEST" <<'PY'
import hashlib, json, shutil, sys
from pathlib import Path
plan = json.load(open(sys.argv[1]))
root = Path(sys.argv[2])
needed = plan['projected_unique_tensor_bytes']
bank_path = root / 'bank/bank.json'
if bank_path.exists():
    bank = json.loads(bank_path.read_text())
    source_hash = hashlib.file_digest(open(sys.argv[3], 'rb'), 'sha256').hexdigest()
    if (bank['source_manifest_sha256'] != source_hash
            or bank['source_index_sha256'] != plan['source_index_sha256']
            or bank['source_config_sha256'] != plan['source_config_sha256']):
        raise SystemExit('Existing bank does not match the reviewed source manifest/index/config')
    needed -= bank['tensor_bytes']
    status_path = root / 'artifacts/sweep-status.json'
    if status_path.exists():
        for entry in json.loads(status_path.read_text()).get('artifacts', {}).values():
            if entry.get('status') == 'static_passed':
                artifact_path = Path(entry['artifact_manifest']).resolve()
                if not artifact_path.is_relative_to(root.resolve()):
                    raise SystemExit('Completed artifact is outside the export root')
                artifact = json.loads(artifact_path.read_text())
                needed -= artifact['weights_storage']['new_shard_bytes']
required = int(max(1 << 30, needed * 1.15))
available = shutil.disk_usage(sys.argv[2]).free
print(json.dumps({'minimum_free_bytes_with_margin': required, 'filesystem_free_bytes': available}))
if available < required:
    raise SystemExit('Insufficient filesystem space; no weight bank was created')
PY
if [[ ! -f "$EXPORT_ROOT/bank/bank.json" ]]; then
    "$PY" -m experiments.chonk_quantization.member_1_quantization.export_grouped bank \
        --source-manifest "$SOURCE_MANIFEST" --output-dir "$EXPORT_ROOT/bank" --workers "$WORKERS"
fi
"$PY" -m experiments.chonk_quantization.member_1_quantization.run_grouped_export \
    --bank-manifest "$EXPORT_ROOT/bank/bank.json" --output-root "$EXPORT_ROOT/artifacts" \
    --workers "$WORKERS" --samples "$SAMPLES"
printf 'Export/static validation finished; model loading remains not_run.\n'
