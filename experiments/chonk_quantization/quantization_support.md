# Quantization support for Chonk experiments

**Research note.** Accessed 2026-11-19. This note records documented framework support and
the support that still has to be verified in this repository. It does not claim that a
generic quantizer can load the Chonk checkpoint.

## What the checked-in pipeline currently does

The branch has separate conversion, evaluation, and inference layers. The relevant
inference configuration is `inference/vllm-apertus2.toml`; it pins a custom vLLM build
(`200556e64`, PR 67) and an image digest (`1bb02ec8...`). Those pins are the compatibility
boundary for experiments: current online documentation describes newer registries and
kernels, but does not prove that the pinned image contains them.

`inference/chonk_vllm.py` selects online `fp8_per_block_static` when `FP8=1` for the
routed, shared, and dense MLP paths. With `FP8=0` it uses the BF16 Hugging Face path.
This is an FP8-versus-BF16 inference switch, not an INT8 or INT4 implementation. The
native evaluation configuration pins Megatron (`2861186...`). The separate pipeline
conversion emits `--dtype bf16` using the Megatron (`42e7a63...`) and Bridge
(`6ccdb3...`) pins. The claimed mixed BF16/FP8 expert checkpoint precision still needs
to be confirmed in the checkpoint loader and its metadata; do not infer it from the
conversion command alone.

## Framework evidence (generic, not Chonk validation)

| Component | Documented format and granularity | Calibration / kernel constraint | GH200 interpretation |
| --- | --- | --- | --- |
| vLLM schemes | `int8_per_channel_static` (FP32 scale per output channel), `int4_per_group_32` (FP16 scale per 32 elements), `fp8_per_block_static` (128x128), `mxfp8`/`mxfp4` (per 32 elements); online schemes can target linear and/or MoE layers | A scheme is only usable when the selected backend has a kernel for the actual layer; method, scheme, and kernel are separate concepts | Registry support is not proof that the pinned custom vLLM image or Chonk model adapter supports it |
| LLM Compressor / compressed-tensors | W8A8-INT8; W4A16/W8A16 integer weight-only; W8A8-FP8; W4AFP8; NVFP4/MXFP4 are FP4 formats, not INT4 | GPTQ/AWQ and static activation quantization use calibration; RTN and dynamic FP8 can be data-free; output is a format-specific checkpoint | SM90 generically supports W8A8-INT8, W4A16/W8A16, W8A8-FP8 and W4AFP8 in the current docs; validate image versions first |
| Transformer Engine | Hopper supports BF16, per-tensor FP8, and FP8 block scaling; blockwise recipes use 1x128 activations and 128x128 weights | FP8 block scaling requires CUDA >=12.9; TE's NVFP4 is E2M1 with FP8 scale per 16 elements plus FP32 global scale | Hopper/SM90 has no native TE MXFP8 or NVFP4 according to the support matrix; do not use NVFP4 as a native GH200 experiment |
| Megatron Core | Low-precision guide exposes delayed/tensorwise/blockwise FP8; MoE guide documents FP8 weights, grouped GEMM, and quantization-alignment padding | FP8 and FP4 modes are mutually exclusive; recipes depend on the installed Transformer Engine | This documents the existing FP8 direction, not native Megatron INT8/INT4 support |
| NVIDIA Model Optimizer through vLLM | ModelOpt checkpoint algorithms documented here are FP8 variants, NVFP4, W4A16_NVFP4, MXFP8 and mixed precision | Loader expects ModelOpt metadata such as `hf_quant_config.json`; the page does not list integer INT8/INT4 checkpoint algorithms | Do not choose ModelOpt as the integer path without a repository/image-specific test |

Sources (official documentation):

- [vLLM quantization](https://docs.vllm.ai/en/stable/features/quantization/)
- [vLLM methods and schemes](https://docs.vllm.ai/en/latest/features/quantization/formats/)
- [LLM Compressor overview](https://docs.vllm.ai/en/stable/features/quantization/llm_compressor/)
- [LLM Compressor compression schemes](https://docs.vllm.ai/projects/llm-compressor/en/latest/guides/compression_schemes/)
- [LLM Compressor PTQ entrypoints](https://docs.vllm.ai/projects/llm-compressor/en/latest/guides/entrypoints/)
- [Transformer Engine datatype and hardware matrix](https://docs.nvidia.com/deeplearning/transformer-engine/support_matrix.html)
- [Transformer Engine NVFP4 format](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html)
- [Megatron Core low-precision training](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/low_precision_training.html)
- [Megatron Core MoE](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html)
- [vLLM NVIDIA Model Optimizer integration](https://docs.vllm.ai/en/stable/features/quantization/modelopt/)

## Candidate experiment boundary

The integer candidates for this project are **weight-only W8A16 and W4A16**. Their A16
activation type may be FP16 or BF16 depending on the actual kernel and image; it must be
recorded rather than assumed. They are
kept as candidates because the existing FP8 switch already identifies the routed,
shared, and dense MLP module scope; the experiment should first determine whether those
same modules can be represented by the pinned vLLM loader and kernels. No group size,
zero-point policy, activation quantization, or algorithm is selected here. Those choices
must come from the installed image and checkpoint format, then be recorded in the run
configuration.

W8A8-INT8 is a separate weights-and-activations experiment. It must not be silently
substituted for W8A16: activation scales, calibration, and kernels change the workload
and the comparison. Likewise, an FP8 expert baseline must not be labelled INT8 merely
because both use eight bits per stored element.

## Chonk-specific validation checklist

Before implementing or running an integer experiment, inspect the pinned environment and
checkpoint on a compute node:

1. Confirm the exact `vllm`, CUDA, PyTorch, Transformer Engine, and compressed-tensors
   versions inside the image; compare their registries with the current docs above.
2. Confirm that the Chonk model class is registered by the pinned vLLM build and that
   its checkpoint tensor names map to the expected linear or fused-MoE modules.
3. Trace the KDA, latent, and SSSGLU gate/up/down projections. These custom paths may
   not have the same quantized kernel contracts as an ordinary dense linear layer.
4. Verify routed experts, shared experts, dense MLPs, router weights, norms, embeddings,
   and the output head separately. Keep the selected module allow-list identical across
   BF16, FP8, W8A16, and W4A16 runs unless the experiment explicitly studies scope.
5. For calibration-based methods, measure token and expert coverage. Sparse MoE routing
   can leave rarely selected experts unobserved; record the dataset, token count,
   sequence length, and per-expert coverage rather than assuming dense calibration is
   representative.
6. Load a tiny or dummy checkpoint first, then one real shard, and compare logits against
   the BF16 path before requesting a long benchmark. Check dequantization scales and
   expert dimensions, including any padding required by grouped GEMM.

The result of this checklist is a compatibility record, not a benchmark result. Until it
exists, report INT8/INT4 support as **unverified for Chonk on the pinned image**.
