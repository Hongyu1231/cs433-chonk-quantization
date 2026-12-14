# Clariden setup

This guide prepares a Windows/PowerShell workstation and a Clariden login
session for the Chonk 120B quantization experiments. It was checked against the
CSCS documentation on 2026-11-19. The reusable examples retain placeholders for
each team member's CSCS username and allocation-specific settings. The account
portal has verified the Unix/SSH username for this workstation; it is filled into the
Git-ignored docs/ssh_config.local. Slurm account, project-store path, and smoke-test
container image still need confirmation.

The [current project repository](https://github.com/Hongyu1231/cs433-chonk-quantization)
contains the report and experiment code. Section 6 records the original setup
against the earlier fork. Use the confirmed CSCS username verbatim, including
@ if present. The ela and clariden aliases pass the complete username to OpenSSH.

## Values to obtain before using compute

Fill these in locally or in the shell that submits a job. Do not commit a file
containing them.

| Placeholder | Meaning | Where to obtain it |
| --- | --- | --- |
| <CSCS_USERNAME> | CSCS Unix/SSH account username | Read the Username field in user-account.cscs.ch/profile; browser sign-in email can differ |
| <SLURM_ACCOUNT> | Slurm accounting project accepted by Clariden | id "$USER", id -gn "$USER", portal project membership, or the project administrator |
| <PROJECT_STORAGE> | Explicit persistent project-store path | Portal/project administrator; normally /capstor/store/cscs/<organization>/<group_id> |
| <CSCS_SMOKE_EDF> | Absolute path to an ARM64 PyTorch EDF readable on Clariden | Team-selected image/EDF; registry access is not assumed |

Do not infer the Slurm account from a project label alone. For the prepared
workstation, resource-specific portal instructions and a successful Clariden
Slurm association query have now confirmed the account in the ignored local
.env. $PROJECT and $STORE were removed from the
Clariden environment in the 2026-11-18 change log, so use the explicit project
path once it is confirmed.

## 1. CSCS account and MFA

1. Ask the project PI/deputy PI to invite each team member to the CSCS project.
   Compute access requires both project membership and an allocation.
2. Complete the account invitation at the CSCS portal and enroll a TOTP
   authenticator when prompted. MFA is required for all CSCS services.
3. Keep the authenticator on a device controlled by the account owner. Do not
   put OTPs, passwords, recovery codes, or tokens in this repository.

Official references: [CSCS access](https://docs.cscs.ch/access/),
[MFA enrollment](https://docs.cscs.ch/access/mfa/), and
[account creation](https://docs.cscs.ch/accounts/account-create/).

## 2. Generate and sign a Windows SSH key

Run these commands in PowerShell on the Windows workstation. The private key
is created locally and must never be printed, uploaded, or copied to the
repository.

    New-Item -ItemType Directory -Force "$HOME/.ssh" | Out-Null
    ssh-keygen -t ed25519 -f "$HOME/.ssh/cscs-key"
    Get-Content "$HOME/.ssh/cscs-key.pub"

Register the public key through the official dashboard:

1. Open [user-account.cscs.ch](https://user-account.cscs.ch/) and sign in with
   the CSCS account.
2. Open **SSH Keys** → **Sign Key**.
3. Paste the contents of cscs-key.pub only, then download the signed
   certificate.
4. Save/move the downloaded certificate next to the private key with the exact
   name cscs-key-cert.pub:

       Move-Item "$HOME/Downloads/cscs-key-cert.pub" "$HOME/.ssh/cscs-key-cert.pub"

   If a different private-key filename was chosen, the certificate must be
   named <private-key>-cert.pub instead.

The CSCS certificate is normally valid for one day. The optional cscs-key CLI
can renew it with cscs-key sign; the browser dashboard is an equivalent
workflow. The CSCS SSH certificate authenticates to CSCS only. It is not a
GitHub credential.

## 3. Configure Ela as the jump host

Copy [ssh_config.example](ssh_config.example) into the local OpenSSH config
and replace <CSCS_USERNAME> in that local copy. On the prepared Windows workstation,
the ignored docs/ssh_config.local already has the confirmed username for both hops;
merge those entries into the config without overwriting existing host entries:

    New-Item -ItemType Directory -Force "$HOME/.ssh" | Out-Null
    notepad "$HOME/.ssh/config"

Paste the example entries, save the file, and then test the two hops:

    ssh ela
    ssh clariden

Alternatively, from this Windows checkout, use the prepared local file directly:

    ssh -F .\docs\ssh_config.local clariden

To inspect its resolved settings without connecting or loading a private key:

    ssh -G -F .\docs\ssh_config.local clariden

The clariden alias routes through ela.cscs.ch using ProxyJump. If
authentication fails, use ssh -v clariden for diagnostics; do not paste the
verbose output into public issue trackers because it can expose local paths.

On the prepared workstation, ssh-add with a timed lifetime returned "agent
refused operation", while direct SSH using the signed certificate succeeded.
An agent-loading error alone is not a reason to regenerate the key. Keep
passphrase entry in your own terminal; never put it in a script or chat.

## 4. Inspect Slurm accounts, partitions, QoS, and allocations

After ssh clariden, run the following read-only checks. They do not submit a
job.

    id "$USER"
    id -gn "$USER"
    sacctmgr -nP show assoc where user="$USER" format=Cluster,Account,Partition,QOS,DefaultQOS
    echo "HOME=$HOME"
    echo "SCRATCH=$SCRATCH"

    sinfo --format="| %20R | %10D | %10s | %10l | %10A |"
    sinfo -p debug
    scontrol show partition=debug
    scontrol show partition normal | grep -o ' QoS=[^ ]*'
    sacctmgr show qos format=name,grptres,maxtres,maxjobspu,maxsubmitpu,maxwall
    squeue --me

Slurm uses the project/account supplied with --account=<SLURM_ACCOUNT> (or -A).
A Unix primary group is useful evidence, but confirm the exact Slurm account
with the portal or project administrator before submitting. If association/QoS
queries are restricted, ask the administrator; an empty response does not prove
that no allocation exists. Check credit balance, validity dates, and Clariden
resource entitlement in the [project portal](https://portal.cscs.ch/projects/76dfaf50235c4456bd0f6c8089f89731/).
Slurm association records do not establish the remaining project credits.
Clariden's current
documentation describes debug as a short testing partition with tight per-user
limits; jobs in debug, normal, preemptable, and low get exclusive use of
allocated nodes. Clariden also has no default MPI plugin; MPI applications must
set the matching --mpi option on srun. The smoke test here is a non-MPI
process.

## 5. Inspect storage and quotas

Clariden's MLP filesystems are:

- Home: /users/$USER (small; suitable for source and configuration).
- Iopsstor scratch: /iopsstor/scratch/cscs/$USER ($SCRATCH when defined;
  temporary, no backup).
- Persistent project store:
  /capstor/store/cscs/<organization>/<group_id> (replace with the confirmed
  <PROJECT_STORAGE> path).
- Optional Capstor scratch: /capstor/scratch/cscs/$USER.
- Project datacache:
  /iopsstor/datacache/cscs/<organization>/<group_id>.

Check quotas on Ela or a Clariden login node:

    quota
    df -h "$HOME" "$SCRATCH"
    export PROJECT_STORAGE='<CONFIRMED_PROJECT_STORAGE>'
    ls -ld "$PROJECT_STORAGE"

Keep the source checkout and small configuration under $HOME or the confirmed
project store. Stage model checkpoints, conversion caches, and job output in
scratch while a job runs, then copy durable results to the project store.

## 6. Clone the fork and configure Git authentication

Use HTTPS for the team fork unless you have set up a GitHub
SSH key. The CSCS certificate cannot authenticate to GitHub.

    mkdir -p "$HOME/src"
    git clone --no-checkout \
      https://github.com/Hongyu1231/apertus2_experiments_cs433.git \
      "$HOME/src/apertus2_experiments_cs433"
    cd "$HOME/src/apertus2_experiments_cs433"

At setup time the private fork exposes only main, so do not attempt to clone its
nonexistent eval-kda-120b-chonk branch. In this NEW checkout, add upstream and
fetch the target base, then select the setup branch yourself:

    git remote add upstream https://github.com/swiss-ai/apertus2_experiments.git
    git fetch upstream eval-kda-120b-chonk
    git switch --no-track -c setup/infrastructure upstream/eval-kda-120b-chonk
    git config remote.pushDefault origin
    git status --short --branch
    git remote -v

These are commands for a new empty checkout, not instructions to switch an
existing dirty checkout. Once the setup branch is committed and pushed,
new team members can instead clone with --branch setup/infrastructure directly.
Until then, the source-only ZIP prepared locally supplies the uncommitted setup
files without a push. After configuring SSH, transfer it from Windows PowerShell:

    scp .deps/chonk-quantization-setup.zip clariden:~/chonk-quantization-setup.zip

In the new Clariden checkout, confirm the base and inspect the archive before
overlaying the setup files:

    git rev-parse HEAD
    # Must match 919b66a2dfa857e75c42ceb7785f51c5e1c9379e for this bundle.
    python3 -m zipfile -l "$HOME/chonk-quantization-setup.zip"
    python3 -m zipfile -e "$HOME/chonk-quantization-setup.zip" "$PWD"
    git status --short

The ZIP contains an explicit allow-list of changed source/docs/config/test files,
including a SHA256 manifest at docs/setup_bundle_manifest.json. It contains no
weights, environments, Git credentials, or key material. Verify the archive's
SHA256 after transfer against the local .deps/chonk-quantization-setup.zip.sha256.

If the fork is private, authenticate to GitHub with the GitHub CLI or a
credential manager. Never place a token in a clone URL or commit it. Inspect existing remotes
before adding one; do not overwrite an unrelated remote.

The pinned spellbook dependency in pyproject.toml uses a GitHub SSH URL.
Either configure a separate GitHub SSH identity, or use this process-scoped
HTTPS rewrite for the one dependency installation. It changes no global Git
configuration and is removed when the shell exits:

    GIT_CONFIG_COUNT=1 \
    GIT_CONFIG_KEY_0='url.https://github.com/.insteadOf' \
    GIT_CONFIG_VALUE_0='ssh://git@github.com/' \
    uv sync --locked --extra prompts

On PowerShell, set the same GIT_CONFIG_* variables immediately before
uv sync and remove them with Remove-Item Env:GIT_CONFIG_* immediately
afterwards. Do not use git config --global for this workaround.

## 7. Prepare Python and the container environment

The Windows .deps directory is not a Clariden runtime. On Clariden, first
check that Python and uv are available for the host orchestration environment:

    python3 --version
    uv --version

If uv is missing, install it into a small separate host tooling environment:

    python3 -m venv "$HOME/.local/share/cs433-tools"
    "$HOME/.local/share/cs433-tools/bin/python" -m pip install uv==0.13.9
    export PATH="$HOME/.local/share/cs433-tools/bin:$PATH"

Then run uv sync --locked --extra prompts using one of the authentication
methods above. Python >=3.11 is required by the unchanged lock. If the host
Python is older, use a Python >=3.11 module/uenv or uv-managed Python
for this host-only environment. Do not install GPU packages into it.

The repository's existing container definitions are worth inspecting before
any model work:

- inference/vllm-apertus2.toml pins a custom JFrog vLLM image and requires
  registry access that has not been verified here.
- evals/hfconverter.toml pins the ARM64 conversion image and also requires
  the corresponding registry access.

CSCS recommends the Container Engine on Clariden. EDFs are passed to srun
with --environment=<EDF>; placing --environment in #SBATCH is discouraged by
the current documentation. An EDF may be referenced by absolute path or by
name from $HOME/.edf or a directory listed in EDF_PATH, and remote images are cached below
$SCRATCH/.edf_imagestore. Select an ARM64-compatible PyTorch/CUDA EDF that
the project can access before setting <CSCS_SMOKE_EDF>.

## 8. Smoke test (uses one GPU node)

The repository smoke script is intentionally small: one gh200 node in debug,
one task, one GPU request when supported, exclusive node allocation, and a
five-minute limit. It runs nvidia-smi, reports CUDA/PyTorch details, and
executes a synchronized tiny CUDA tensor allocation inside the selected EDF.
It writes to logs/slurm/gpu-smoke-%j.out; create that directory before
submission.

Before any submission, inspect the script and confirm the account, EDF, and
project allocation with the team:

    sed -n '1,220p' scripts/slurm/test_gpu.sh
    bash -n scripts/slurm/test_gpu.sh

Use sinfo -p debug and scontrol show partition=debug again before submission.
The five-minute limit includes container startup; a first image pull may require
preparing the image cache first.

The following block submits a short Clariden job, which is billed to the
project account. Replace the two quoted values with confirmed values; do not put
secrets in either variable.

    export CSCS_SLURM_ACCOUNT='REPLACE_WITH_CONFIRMED_SLURM_ACCOUNT'
    export CSCS_SMOKE_EDF='/absolute/path/to/arm64-pytorch.toml'
    mkdir -p logs/slurm
    sbatch --account="$CSCS_SLURM_ACCOUNT" \
      scripts/slurm/test_gpu.sh

After submission, monitor or cancel only the job you own:

    squeue --me
    tail -f logs/slurm/gpu-smoke-<JOB_ID>.out
    sacct -j <JOB_ID> --format=JobID,State,Elapsed,AllocTRES,MaxRSS,ExitCode
    scancel <JOB_ID>

The --gpus-per-task=1 request follows the documented per-rank GPU binding. If the
site rejects it, consult the administrator before changing both the SBATCH and
srun flags; removing a GPU request can expose all four devices. Clariden debug allocations are
node-exclusive, so one requested GPU still consumes the allocated GH200 node;
the script prints CUDA_VISIBLE_DEVICES so the actual assignment is visible.

## 9. Existing evaluation pipeline warning

evals/chonk_pipeline.py is a launcher, not a dry-run planner. It calls Slurm
submission helpers for conversion, vLLM serving, and evaluations. There is no
dry-run switch in the existing script. Reading help is safe:

    uv run --locked python evals/chonk_pipeline.py --help

Before running the pipeline or any rendered sbatch script, check the account,
model/checkpoint paths, EDFs, datasets and expected node-hour cost. Use the new quantization workflow's validation
and render/plan commands for local, non-submitting checks first.

## Official references

- [CSCS access prerequisites](https://docs.cscs.ch/access/)
- [MFA](https://docs.cscs.ch/access/mfa/)
- [SSH keys and Ela jump host](https://docs.cscs.ch/access/ssh/)
- [Clariden](https://docs.cscs.ch/clusters/clariden/)
- [Slurm accounts, partitions, QoS, and GH200 allocation](https://docs.cscs.ch/running/slurm/)
- [MLP filesystems and storage](https://docs.cscs.ch/platforms/mlp/)
- [Quota checks](https://docs.cscs.ch/storage/filesystems/)
- [Container Engine](https://docs.cscs.ch/software/container-engine/)
- [Using EDFs with srun](https://docs.cscs.ch/software/container-engine/run/)
- [EDF reference](https://docs.cscs.ch/software/container-engine/edf/)
