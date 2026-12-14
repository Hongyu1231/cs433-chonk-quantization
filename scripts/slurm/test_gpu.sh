#!/usr/bin/env bash
# Submit only after explicit approval, from the repository root:
# mkdir -p logs/slurm
# sbatch --account="$SLURM_ACCOUNT" scripts/slurm/test_gpu.sh
# A one-GPU step still reserves/bills a complete exclusive GH200 node.
# Policy verified 2026-11-19: https://docs.cscs.ch/clusters/clariden/
# Resource flags: https://docs.cscs.ch/running/slurm/
#SBATCH --job-name=cs433-gpu-smoke
#SBATCH --account=REPLACE_WITH_SLURM_ACCOUNT
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --mem=450G
#SBATCH --time=00:05:00
#SBATCH --output=logs/slurm/gpu-smoke-%j.out
#SBATCH --error=logs/slurm/gpu-smoke-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch only after approval; do not run on a login node}"
: "${CSCS_SMOKE_EDF:?Set an absolute path to an approved ARM64 PyTorch EDF}"
[[ "$CSCS_SMOKE_EDF" = /* && -r "$CSCS_SMOKE_EDF" ]] || {
    printf 'CSCS_SMOKE_EDF must be an absolute readable EDF path\n' >&2
    exit 2
}
printf 'Job=%s account=%s\n' "$SLURM_JOB_ID" "${SLURM_JOB_ACCOUNT:-unknown}"
# Non-MPI Python step: no --mpi plugin is required.
srun --ntasks=1 --gpus-per-task=1 --network=disable_rdzv_get --environment="$CSCS_SMOKE_EDF" bash -c '
set -euo pipefail
hostname
printf "CUDA_VISIBLE_DEVICES=%s\n" "${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi
python - <<"PY"
import platform
import torch

print("Architecture:", platform.machine())
print("PyTorch:", torch.__version__, "CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("FAIL: PyTorch cannot access CUDA")
print("Visible GPU count:", torch.cuda.device_count())
for index in range(torch.cuda.device_count()):
    device = torch.cuda.get_device_properties(index)
    print(index, device.name, "bytes:", device.total_memory,
          "compute capability:", (device.major, device.minor))
value = torch.ones(16, device="cuda") + 1
torch.cuda.synchronize()
assert value.sum().item() == 32
print("PASS: small CUDA allocation, operation, and synchronization")
PY
'
