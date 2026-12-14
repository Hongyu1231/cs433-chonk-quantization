# Member 3 | Chonk weight size and serving performance

[All 37 configurations](../report/data/grouped-member3-comparison.md) ·
[Exact weight sizes](model_sizes.md) ·
[Job and repetition records](../report/data/grouped-member3-results.json) ·
[Report draft](../report/latex/main.pdf)

The completed sweep compares 18 weight groups in FP8 and MXFP4 against
`baseline-bf16`. Each variant changes one group. All 36 candidates used
native loading for timing. Of these, 16 improved median output throughput
on this workload. The largest observed gain was 43.79% for
`moe_shared_output-fp4`. Its three rates varied from 220.34 to 321.52
tokens/s. Each candidate ran in one allocation, so this ranking needs
confirmation across independent jobs.

## Reproduce the published results locally

Run commands from the repository root. No GPU or cluster access is needed
to regenerate the size table or the paper's plots. Local checks used Python
3.11.3. The following command prints the Markdown in [model_sizes.md](model_sizes.md)
using the committed export, source inspection and initial smoke records.

```bash
python -m experiments.chonk_quantization.member_3_performance.size_table
```

Expect 37 rows. The smoke column records the initial load test. For actual
timing paths, consult the performance records linked above. To regenerate
Table II, Figure 2 and the paper, follow the [LaTeX instructions](../report/latex/README.md).
The [standalone PNG plots](../report/data/README.md) use a separate script.

## Interpret the measurements

| Quantity | Definition |
| --- | --- |
| Logical size | Serialized tensor bytes including scales, excluding headers, indices and tokenizer files. BF16 has 216,537,179,792 bytes. GB means 10⁹ bytes. |
| Shared export storage | [380,556,472,320 allocated bytes](../report/data/grouped-sweep-20261209.json) for the export tree, counting each hard-linked file once. |
| Throughput | Median generated tokens/s over three repetitions. Change is `100 × (variant / control − 1)`. |
| Peak GPU memory | Maximum of one-second per-device samples from server readiness through warmups and measurements, including preallocated KV cache. Savings are `100 × (1 − variant / control)`. |
| Latency | For TTFT, inter-token and end-to-end latency, take the median of each repetition's corresponding percentile in ms. |

Each of the 19 verified Slurm jobs ran its own BF16 control and one or two
candidates. This gives 55 serving runs and 165 measured repetitions. Always
match by `job_id` before computing relative changes. The first BF16 row in the
comparison table illustrates one control. The [historical four-node run](../../../docs/benchmark_2026-11-19.md)
has a different topology and is excluded from these denominators.

## Verify against raw archives

This optional check requires the 19 original job archives under
`experiments/chonk_quantization/results/` and Git history containing Member 2's
quality commit `49c50b4f2e5d024aafbc232510259c464c64f730`. The archives are
external to Git. See [PILOT.md](PILOT.md) for their layout and collection.
Run this Python block from the repository root with assertions enabled.
It selects the published jobs by file name, checks their hashes, rebuilds
the joined dataset and checks both published outputs.

```python
from pathlib import Path
import hashlib, json
from experiments.chonk_quantization.member_3_performance.collect_results import collect, render_comparison

project = Path("experiments/chonk_quantization")
data = project / "report/data"
expected = json.loads((data / "grouped-member3-results.json").read_bytes())
archives = []
for job in expected["performance_jobs"].values():
    path = project / "results" / job["archive_file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == job["archive_sha256"], path
    archives.append(path)
actual = collect(archives)
assert actual == expected
assert render_comparison(actual).strip() == (data / "grouped-member3-comparison.md").read_text(encoding="utf-8").strip()
print(len(archives), "archives verified")
```

Expected output is `19 archives verified`. The collector joins export and
WikiText-2 records by `artifact_id` and verifies serving settings, loader
evidence and repetition hashes. Keep raw logs, archives and weights outside Git.

## Repeat the benchmark on Clariden

1. Obtain access to the [grouped artifacts](../team/MEMBER1_GROUPED_HANDOFF.md)
   and the [pinned serving environment](../../../inference/vllm-apertus2.toml).
   Use the code commit and container digest recorded for the job being reproduced.
2. Follow the [pilot preflight and Slurm instructions](PILOT.md) for BF16
   and `attention_qkv-fp8`. The preflight checks manifests and shard access.
   Only the submission steps allocate GPUs.
3. For extended paths, follow [NATIVE_LOADER.md](NATIVE_LOADER.md) to validate
   direct loading or the required custom profile. Match the BF16 control to
   that profile. Native loading can still involve BF16 arithmetic inside a kernel.
4. Archive each completed job separately and retain failed attempts in the
   provenance records. Use [collect_results.py](collect_results.py) for new
   archives. The exact equality test above applies to the original jobs only.

The [runner](pilot.py) and [batch script](pilot.sbatch) use the shared
[benchmark workflow](../benchmarking/README.md). The earlier `loading.py` and
`run_performance.py` interfaces and draft YAML files are historical scaffolds.

Member 3's report sources are [Abstract](../report/latex/sections/abstract.tex),
[Experimental setup](../report/latex/sections/setup.tex),
[Performance results](../report/latex/sections/results_performance.tex)
and [AI use](../report/latex/sections/member3_ai.tex).
