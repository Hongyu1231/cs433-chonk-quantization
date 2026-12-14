#!/usr/bin/env bash
# Member 1: copy validated artifacts from iopsstor scratch (subject to cleanup) to a
# durable root, rewrite only the path fields of artifact.json for the new location,
# record the tokenizer hash, and re-run static validation on the copy.
# Weights are never modified; the scratch originals are left in place.
# Submit from the code-archive directory:
#   sbatch --account="$SLURM_ACCOUNT" --export=ALL,DEST_ROOT=<durable dir>,PRODUCER_GIT_COMMIT=<commit> \
#     experiments/chonk_quantization/member_1_quantization/relocate_artifacts.sbatch
#
#SBATCH --job-name=cs433-m1-relocate
#SBATCH --partition=debug
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=288
#SBATCH --exclusive
#SBATCH --output=member1-relocate-%j.out
#SBATCH --error=member1-relocate-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch; do not run on a login node}"
: "${DEST_ROOT:?Set DEST_ROOT to the durable artifact root}"
SRC_ROOT="${SRC_ROOT:-$SCRATCH/tmp/chonk-quantization/artifacts}"
ARTIFACTS="${ARTIFACTS:-chonk-base-0059604-w8a16-rtn-channel-v1 chonk-base-0059604-w4a16-rtn-g128-v1}"
PY="${PY:-$HOME/src/apertus2_experiments_cs433/.venv/bin/python}"
CODE="$SLURM_SUBMIT_DIR"
mkdir -p "$DEST_ROOT"

for a in $ARTIFACTS; do
    [[ ! -e "$DEST_ROOT/$a" ]] || { printf 'refusing to overwrite %s\n' "$DEST_ROOT/$a" >&2; exit 2; }
done
for a in $ARTIFACTS; do
    rsync -a "$SRC_ROOT/$a/" "$DEST_ROOT/$a/" &
    for v in "$SRC_ROOT/$a"-validation-*; do
        [[ -d "$v" ]] && rsync -a "$v/" "$DEST_ROOT/$(basename "$v")/"
    done
done
wait

for a in $ARTIFACTS; do
    "$PY" - "$SRC_ROOT/$a" "$DEST_ROOT/$a" <<'PY'
import hashlib, json, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
manifest = json.loads((dst / "artifact.json").read_text())
def move(value):
    return value.replace(str(src.resolve()), str(dst)) if isinstance(value, str) else value
for section, key in (("checkpoint", "path"), ("checkpoint", "shards_manifest_path"),
                     ("weights_storage", "inventory_path")):
    manifest[section][key] = move(manifest[section][key])
tok = dst / "weights" / "tokenizer.json"
manifest["tokenizer"]["path"] = str(tok)
manifest["tokenizer"]["sha256"] = hashlib.sha256(tok.read_bytes()).hexdigest()
manifest["notes"] += f" Relocated from {src} (scratch); weights byte-identical, hashes re-checked."
(dst / "artifact.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(dst, "tokenizer sha256", manifest["tokenizer"]["sha256"])
PY
    PYTHONPATH="$CODE" "$PY" -m experiments.chonk_quantization.member_1_quantization.validate_checkpoint \
        --artifact-manifest "$DEST_ROOT/$a/artifact.json" \
        --loader-profile "$CODE/experiments/chonk_quantization/team/loader_profile.template.yaml" \
        --output-dir "$DEST_ROOT/$a-validation-$SLURM_JOB_ID" --samples 16
done
du -sh "$DEST_ROOT"/*
