# Clariden preflight

`preflight.py` is a bounded, read-only diagnostic for a Clariden login node. It
collects the current Unix identity, only the `HOME` and `SCRATCH` paths, host
information, Slurm association/partition/debug/QoS information, and quota output.
It does not run or submit any scheduler job and never imports GPU libraries or
opens checkpoint tensor files.

Run it after SSH login, from the repository root:

```bash
python3 scripts/clariden/preflight.py \
  --project-store /capstor/store/cscs/<organization>/<group_id> \
  --hf-checkpoint /path/to/verified/hf/checkpoint \
  --native-root /path/to/native/checkpoint/root \
  --edf /path/to/approved/container.toml \
  --output "$SCRATCH/tmp/chonk-preflight-$(date -u +%Y%m%dT%H%M%SZ).json"
```

Every diagnostic command has a 30-second timeout, uses an argument list without
a shell, and limits captured output. The output file is created exclusively so a
previous report is never overwritten. Use `--output` under scratch or an already
created project directory; the tool does not create parent directories.

The HF check reads `config.json` and `model.safetensors.index.json` only. It
reports a small allow-list of config metadata, verifies each indexed shard stays
inside the checkpoint directory after symlink resolution, checks readability and
existence, and sums unique shard file lengths. It never deserializes model data.
The native check lists only direct `iter_<digits>` children and reads at most 128
characters from `latest_checkpointed_iteration.txt`; it performs no recursive scan.

The report is diagnostic evidence, not authorization to run a job. Review the
account, partition/QoS, storage permissions, checkpoint index, and EDF path before
rendering or submitting any benchmark. A portal resource may be present while a
specific Clariden offering is unavailable or erred; the report records what the
login node says at the time of the check.
