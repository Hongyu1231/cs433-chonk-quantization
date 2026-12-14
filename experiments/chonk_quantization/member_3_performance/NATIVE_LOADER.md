# Native loader extension for the remaining grouped artifacts

The completed benchmark covers all 36 low-precision variants. The table
below covers the 20 variants added after the initial set of 16. The
published quality runs used the BF16-on-load adapter for these 20 variants.

| Weights | Variants | Native implementation or test |
| --- | ---: | --- |
| KDA gate input and gate output | 4 | Direct native smoke passed in jobs `4158764` and `4158766` |
| KDA decay output | 2 | Direct native smoke failed on kernel input layout. The experimental `kda_decay_output` profile requests a dense 128-element row stride. |
| KDA QKV, beta, decay input | 6 | Experimental `kda_split` profile |
| KDA convolution | 2 | Experimental `kda_convolution` profile |
| MoE router | 2 | Experimental `moe_router` profile |
| MoE expert input and output | 4 | Experimental `moe_experts` profile |

The split KDA profile disassembles the original mixed-precision projection
into five linears. Its beta projection pads 28 outputs to 128 before the
GEMM and removes the padding before the recurrent core. The convolution
profile retains packed weights and scales on the device, and decodes four
taps within the pinned prefill and decode kernels. The router profile
preserves the quantile-balancing state and presents FP32 logits to the
existing routing function. The expert profile stores W13 or W2 in the
exported low-precision representation and decodes one tile at a time inside
the Triton GEMM. The other stage stays BF16. Both GEMMs use BF16 inputs to
the tensor-core dot product. The profile retains the existing expert
parallelism, routing, and SSSGLU implementation. The pinned GH200 runtime
passed the loader and generation checks for all profiles listed here.

| Configurations | Slurm job | Experiment | Source commit |
| --- | --- | --- | --- |
| KDA gate input, FP8 and MXFP4 | `4166569` | Matched benchmark | `d9f0aee` |
| KDA gate output, FP8 and MXFP4 | `4166571` | Matched benchmark | `d9f0aee` |
| KDA QKV, beta, decay input, FP8 | `4166549` | Smoke | `dbb8cd1` |
| KDA QKV, beta, decay input, MXFP4 | `4166551` | Smoke | `dbb8cd1` |
| KDA convolution, FP8 and MXFP4 | `4166553` | Smoke | `dbb8cd1` |
| MoE router, FP8 and MXFP4 | `4166555` | Smoke | `dbb8cd1` |
| MoE expert input and output, FP8 | `4166557` | Smoke, Triton compilation failed | `dbb8cd1` |
| MoE expert input and output, MXFP4 | `4166559` | Smoke | `dbb8cd1` |
| KDA decay output, FP8 and MXFP4 | `4166597` | Smoke, activation layout failed | `41af424` |
| MoE expert input and output, FP8 | `4167816` | Smoke, passed after FP8 masked-load fix | `e439687` |
| KDA decay output, FP8 and MXFP4 | `4167818` | Smoke, passed with explicit aligned copy | `e439687` |
| KDA convolution, MoE router, MXFP4 experts | `4167795`, `4167797`, `4167799` | Matched benchmarks | `91851d7` |
| KDA QKV, beta, decay input | `4168451`, `4168453`, `4168457` | Matched benchmarks with isolated compiler caches | `a319307` |
| KDA decay output, FP8 experts | `4168459`, `4168461` | Matched benchmarks | `a319307` |

Use the original BF16 checkpoint under the same experimental profile for a
matched check. Capture custom profile markers, the selected low-precision
scheme, the artifact ID, runtime image and the smoke log. Do not add a
performance point based on a completed scheduler state alone.

To validate one experimental profile with the existing smoke runner on
Clariden, select the profile and candidates, then review the Slurm request:

```bash
export ARTIFACT_ROOT=/path/to/grouped-fp-20261203-v1/artifacts
export CONTAINER_EDF="$PWD/inference/vllm-apertus2.toml"
export FP8_A16_SHIM=0 DEQUANT_VIEWS=''
export CHONK_MEMBER3_NATIVE_PROFILE=kda_split
export PYTHONPATH="$PWD/experiments/chonk_quantization/member_3_performance/native_vllm_shim"
export VARIANTS='baseline-bf16 kda_qkv-fp8 kda_beta-fp8 kda_decay_input-fp8'
sbatch --test-only --account=infra01 --partition=normal \
  experiments/chonk_quantization/member_1_quantization/smoke_grouped.sbatch
```

After the smoke job completes, archive its results from
`$SCRATCH/tmp/chonk-quantization/smoke-grouped` with the job ID as the archive's
top-level directory. Verify the archive with the commit used on Clariden.

```bash
python -m experiments.chonk_quantization.member_3_performance.verify_native_smoke \
  "$archive" --job "$job" --commit "$commit" --profile kda_split \
  --variants baseline-bf16 kda_qkv-fp8 kda_beta-fp8 kda_decay_input-fp8 \
  --output "experiments/chonk_quantization/report/data/member3-native-smoke-$job.json"
```

Commit successfully verified evidence before submitting the benchmark from
that checkout. Export `CHONK_MEMBER3_NATIVE_PROFILE` with the same profile and
pass up to two validated candidates as arguments to `pilot.sbatch`. The
benchmark includes a BF16 control under the same profile. Direct-load
validation and benchmarks omit the profile. Revalidate a custom profile after
its source changes.
