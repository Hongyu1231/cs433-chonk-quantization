# Paired Clariden performance pilot

The pilot compares `baseline-bf16` and `attention_qkv-fp8`, both derived
from HF `base-iter-0059604` in the same weight bank. The FP8 target was the
largest logical weight saving among the six native FP8 smoke passes
(211,891,680 bytes, 0.097855%). Both passed in smoke job 4100914.

Use [the pinned EDF](../../../inference/vllm-apertus2.toml) with vLLM
`0.28.0+apertus2.200556e64`, compressed-tensors 0.17.0 and torch 2.13.0a0.
BF16 uses the direct HF loader. FP8 uses the compressed-tensors W8A16 FP8
loader with the Member 1 shim for the static input flag. Both serve from their
exported directories. The server environment clears `CHONK_DEQUANT_MAP`. Confirm
the FP8 shim and actual kernel from the full server log when reviewing the run.

| Setting | Both pilot variants |
| --- | --- |
| Device layout | 1 node, 4 GH200, TP=1, DP=4 local, EP enabled |
| MoE | `allgather_reducescatter`, Triton backend, BF16 activations |
| Scheduler | Context 4096, 8 sequences per engine, 512 batched tokens, 0.90 GPU utilization, prefix cache disabled |
| Requests | Random 3968 input / 128 output tokens, ignore EOS, infinite request rate, global client concurrency 8, seed 1234 |
| Repetitions | 16 warmups and 128 measured requests in each of 3 repetitions per variant |
| Order | BF16 then FP8 in the same allocation |

The historical HF control used 4 nodes, 16 GPUs and a 0.95 memory utilization
setting. Use its workload as a reference and use this pilot's BF16 measurement
as the denominator. If startup timing becomes a comparison metric, repeat in
reverse order to check shared-storage cache effects.

## Login-node checks

From the clean Member 3 checkout on Clariden, before any GPU submission:

```bash
export ARTIFACT_ROOT=/capstor/store/cscs/swissai/infra01/users/hongyuchen/cs433/chonk_quantization/grouped-fp-20261203-v1/artifacts
python3 -m experiments.chonk_quantization.member_3_performance.pilot --artifact-root "$ARTIFACT_ROOT"
command -v sbatch
sacctmgr -nP show assoc where user="$USER" format=Cluster,Account,Partition,QOS,DefaultQOS
sinfo -o '%P %a %l %D'
bash -n experiments/chonk_quantization/member_3_performance/pilot.sbatch
```

The login-node preflight runs on Python 3.6 or later. The benchmark execution
uses the Python environment provided by the pinned EDF.

The preflight prints two artifact records after checking the published manifest
hashes, source and bank identity, tokenizer, index and config, and opening each
indexed shard with read access. It does not read the tensor payload or invoke
Slurm. Check the intended account/partition association and 90-minute time
limit before testing the batch request. In an existing main checkout, the
[original preflight](../../../scripts/clariden/README.md) can check one HF
weights directory at a time.

With `SLURM_ACCOUNT` and `SLURM_PARTITION` set to the confirmed values, test
scheduling without submitting a job:

```bash
sbatch --test-only --account="$SLURM_ACCOUNT" --partition="$SLURM_PARTITION" \
  experiments/chonk_quantization/member_3_performance/pilot.sbatch
```

Expected output is a scheduling estimate or a specific account, partition or
resource rejection. Once the estimate looks right, run the same command
without `--test-only` and with `CS433_BENCHMARK_APPROVED=1` exported.

## Remaining native variants

The default batch still runs the original BF16 and attention QKV FP8 pair.
Supply one or two passing native variant IDs after `pilot.sbatch` to select
new candidates. The runner includes the BF16 baseline automatically. The
seven matrix entries cover the thirteen other native candidates:

| Index | Candidates alongside BF16 |
| --- | --- |
| 0 | `attention_qkv-fp4` |
| 1 | `attention_gate-fp8`, `attention_gate-fp4` |
| 2 | `attention_output-fp8`, `attention_output-fp4` |
| 3 | `moe_latent_down-fp8`, `moe_latent_down-fp4` |
| 4 | `moe_latent_up-fp8`, `moe_latent_up-fp4` |
| 5 | `moe_shared_input-fp8`, `moe_shared_input-fp4` |
| 6 | `moe_shared_output-fp8`, `moe_shared_output-fp4` |

Use index 0 to verify MXFP4 end to end. Run these from a clean Clariden checkout
with `ARTIFACT_ROOT` exported:

```bash
batch=experiments/chonk_quantization/member_3_performance/pilot.sbatch
sbatch --test-only --account="$SLURM_ACCOUNT" --partition="$SLURM_PARTITION" \
  "$batch" attention_qkv-fp4
sbatch --account="$SLURM_ACCOUNT" --partition="$SLURM_PARTITION" \
  --export=ALL,CS433_BENCHMARK_APPROVED=1 "$batch" attention_qkv-fp4
```

After validating the MXFP4 job, the remaining six entries can be submitted as
a Slurm array with one concurrent allocation. Use the partition chosen for
the run; if it rejects arrays, submit the variant pairs individually.

```bash
sbatch --account="$SLURM_ACCOUNT" --partition="$SLURM_PARTITION" \
  --array=1-6%1 --export=ALL,CS433_BENCHMARK_APPROVED=1 "$batch"
```

Inspect and archive results by each task's `SLURM_JOB_ID`. Each task starts
its own BF16 serving process and pairs its candidates against that control.
The runner rejects a variant without passing native smoke evidence.

## Retained evidence

Results go under `$SCRATCH/tmp/chonk-quantization/member3-pilot/<job-id>/`.
Each variant retains its manifest, serving command, runtime versions, server
log, shared benchmark client plan, repetition JSON/logs and 1-second GPU memory
samples. GPU peaks cover warmups and measured requests after server health;
they include the preallocated KV cache. Each summary preserves the per-run
latencies and output throughput, along with both the exported tensor payload
size and the shared normalizer's separate shard-file-plus-index size. Track
Slurm elapsed time and state separately via `sacct` with the job ID. The
pilot is complete only after both summaries pass the matched request and
output-token count checks and `pair-status.json` is present.

Archive each completed job separately, with the numeric job ID as the top
directory. Replace the example ID with the job or array task ID:

```bash
job=4131827
tar -C "$SCRATCH/tmp/chonk-quantization/member3-pilot" -czf \
  "$HOME/member3-job-$job.tar.gz" "$job"
```

Keep archives outside Git. The publication join uses the pinned Member 2
quality commit, the grouped export and the job archives. If needed, fetch
`member2/chonk-quality-evaluation` to make that commit available locally.
Run from the repository root, passing one `--archive` per completed job:

```bash
python -m experiments.chonk_quantization.member_3_performance.collect_results \
  --archive /path/to/member3-job-4131827.tar.gz
```

The collector checks raw JSON and manifest hashes, matches each job's workload
and serving settings to its BF16 control, and joins performance and WikiText-2
quality values to the 37 exact export sizes by `artifact_id`. It emits JSON
with artifact and job identities while omitting login paths and usernames.
