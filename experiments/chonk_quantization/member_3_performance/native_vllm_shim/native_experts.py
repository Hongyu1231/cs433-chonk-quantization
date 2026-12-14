"""Experimental per-projection packed weights for the pinned Triton MoE path."""

import re
import sys


PACKED_EXPERT = re.compile(
    r"^(.*\.mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj))\.weight_packed$"
)


def remap_packed_experts(weights):
    for name, weight in weights:
        if match := PACKED_EXPERT.fullmatch(name):
            name = match[1] + ".weight"
        yield name, weight


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"unexpected pinned Triton MoE source near {before!r}")
    return source.replace(before, after, 1)


# Decode only the current GEMM tile. GPU storage remains FP8 or packed MXFP4.
PACKED_TILE = """        if MEMBER3_WEIGHT_BITS:
            abs_k = offs_k[:, None] + k * BLOCK_SIZE_K
            valid = abs_k < K
            b_row = b_ptr + off_experts * stride_be + offs_bn[None, :] * stride_bn
            scale_row = b_scale_ptr + off_experts * stride_bse
            if MEMBER3_WEIGHT_BITS == 8:
                b_bytes = (b_row + abs_k * stride_bk).to(tl.pointer_type(tl.uint8))
                b = tl.load(b_bytes, mask=valid, other=0).to(tl.float8e4nv, bitcast=True)
                scale = tl.load(
                    scale_row + (offs_bn[None, :] // 128) * stride_bsn
                    + (abs_k // 128) * stride_bsk, mask=valid, other=0,
                )
                b = (b.to(tl.float32) * scale).to(compute_type)
            else:
                byte = tl.load(b_row + (abs_k // 2) * stride_bk, mask=valid, other=0)
                code = (byte >> ((abs_k % 2) * 4)) & 15
                exp = (code >> 1) & 3
                frac = (code & 1).to(tl.float32) * 0.5
                value = tl.where(exp == 0, frac, (1 + frac) * tl.exp2(exp.to(tl.float32) - 1))
                signed = tl.where((code & 8) != 0, -value, value)
                scale = tl.load(
                    scale_row + offs_bn[None, :] * stride_bsn
                    + (abs_k // 32) * stride_bsk, mask=valid, other=127,
                )
                b = (signed * tl.exp2(scale.to(tl.float32) - 127)).to(compute_type)
"""


def extend_fused_moe_source(source):
    start = source.index("def fused_moe_kernel(")
    end = source.index("\ndef invoke_fused_moe_wna16_cuda_kernel(", start)
    kernel = source[start:end]
    kernel = replace_once(
        kernel,
        "    USE_TD: tl.constexpr = False,",
        "    USE_TD: tl.constexpr = False,\n    MEMBER3_WEIGHT_BITS: tl.constexpr = 0,",
    )
    kernel = replace_once(
        kernel,
        "            b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)",
        "            if not MEMBER3_WEIGHT_BITS:\n"
        "                b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)",
    )
    kernel = replace_once(
        kernel,
        "        # We accumulate along the K dimension.",
        PACKED_TILE + "        # We accumulate along the K dimension.",
    )
    source = source[:start] + kernel + source[end:]
    start = source.index("def invoke_fused_moe_triton_kernel(")
    end = source.index("\ndef dispatch_fused_moe_kernel(", start)
    launch = source[start:end]
    launch = replace_once(
        launch,
        "    is_quantized = B_scale is not None",
        """    is_quantized = B_scale is not None
    mixed = is_quantized and not (
        use_fp8_w8a8 or use_int8_w8a8 or use_int8_w8a16 or use_int4_w4a16
    )
    member3_bits = 0
    if mixed:
        if B.dtype == torch.float8_e4m3fn and B_scale.dtype == torch.float32:
            member3_bits = 8
            assert B.shape[2] == A.shape[1]
        elif B.dtype == torch.uint8 and B_scale.dtype == torch.uint8:
            member3_bits = 4
            assert B.shape[2] * 2 == A.shape[1]
        else:
            raise ValueError("unexpected packed MoE GEMM weight and scale dtypes")""",
    )
    launch = replace_once(
        launch,
        "        assert B_scale is None",
        "        assert B_scale is None or member3_bits",
    )
    launch = replace_once(
        launch,
        "        B.size(2),",
        "        A.size(1) if member3_bits else B.size(2),",
    )
    launch = replace_once(
        launch,
        "        USE_TD=use_td,",
        "        USE_TD=use_td,\n        MEMBER3_WEIGHT_BITS=member3_bits,",
    )
    return source[:start] + launch + source[end:]


def extend_triton_experts_source(source):
    start = source.index("class TritonExperts(")
    end = source.index("\nclass TritonWNA16Experts(", start)
    experts = source[start:end]
    experts = replace_once(
        experts,
        "            assert hidden_states.size(-1) == w1.size(2), (",
        "            w1_logical_k = w1.size(2) * (2 if w1.dtype == torch.uint8 else 1)\n"
        "            assert hidden_states.size(-1) == w1_logical_k, (",
    )
    experts = replace_once(
        experts,
        "            w1.size(),\n            w2.size(),",
        "            (*w1.shape[:2], w1.size(2) * (2 if w1.dtype == torch.uint8 else 1)),\n"
        "            (*w2.shape[:2], w2.size(2) * (2 if w2.dtype == torch.uint8 else 1)),",
    )
    return source[:start] + experts + source[end:]


def patch_experts(apertus):
    import torch
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe import (
        CompressedTensorsMoEMethod,
    )
    from vllm.model_executor.utils import set_weight_attrs

    class MixedTritonExperts(TritonExperts):
        members = (None, None)

        @property
        def w1_scale(self):
            return self.members[0]

        @property
        def w2_scale(self):
            return self.members[1]

    class MixedExpertMethod(UnquantizedFusedMoEMethod):
        def __init__(self, moe, stage, bits, name):
            super().__init__(moe)
            if (
                self.experts_cls is not TritonExperts
                or moe.moe_parallel_config.tp_size != 1
            ):
                raise ValueError(
                    "mixed expert weights require the standard Triton backend and TP=1"
                )
            self.stage = stage
            self.bits = bits
            self.name = name
            self.experts_cls = MixedTritonExperts

        def create_weights(self, layer, **kwargs):
            super().create_weights(layer, **kwargs)
            name = f"{self.stage}_weight"
            weights = getattr(layer, name)
            experts, rows, cols = weights.shape
            if rows % 128 or cols % 128 or (rows % 256 and self.stage == "w13"):
                raise ValueError(f"unsupported mixed MoE dimensions: {weights.shape}")
            if self.bits == 8:
                storage = weights.new_empty(weights.shape, dtype=torch.float8_e4m3fn)
                scales = weights.new_empty(
                    (experts, rows // 128, cols // 128), dtype=torch.float32
                )
                scale_method = "block"
            else:
                storage = weights.new_empty(
                    (experts, rows, cols // 2), dtype=torch.uint8
                )
                scales = weights.new_empty(
                    (experts, rows, cols // 32), dtype=torch.uint8
                )
                scale_method = "group"
            setattr(layer, name, torch.nn.Parameter(storage, requires_grad=False))
            scale_name = f"{name}_scale"
            layer.register_parameter(
                scale_name, torch.nn.Parameter(scales, requires_grad=False)
            )
            # create_weights consumes geometry and forwards the remaining
            # loading attributes. Only weight_loader is needed on these params.
            attrs = {"weight_loader": kwargs["weight_loader"]}
            set_weight_attrs(getattr(layer, name), attrs)
            set_weight_attrs(
                getattr(layer, scale_name), {**attrs, "quant_method": scale_method}
            )

        def process_weights_after_loading(self, layer):
            super().process_weights_after_loading(layer)
            scale = getattr(layer, f"{self.stage}_weight_scale")
            experts = self.moe_kernel.fused_experts
            experts.members = (scale, None) if self.stage == "w13" else (None, scale)
            print(
                f"[member3-native] moe_experts {self.name}: {self.stage}, {self.bits}-bit tiles",
                file=sys.stderr,
                flush=True,
            )

    original = CompressedTensorsMoEMethod.get_moe_method

    def get_method(config, layer, layer_name):
        gate, up, down = (
            config.get_scheme_dict(layer, f"{layer_name}.0.{name}_proj")
            for name in ("gate", "up", "down")
        )
        if gate == up and bool(gate) != bool(down):
            scheme = gate or down
            weight = scheme["weights"]
            if (
                scheme["input_activations"] is not None
                or not weight.symmetric
                or weight.num_bits not in (4, 8)
                or (
                    weight.num_bits == 8
                    and list(weight.block_structure or ()) != [128, 128]
                )
                or (weight.num_bits == 4 and weight.group_size != 32)
            ):
                raise ValueError(
                    f"{layer_name}: unsupported mixed expert quantization scheme"
                )
            return MixedExpertMethod(
                layer.moe_config, "w13" if gate else "w2", weight.num_bits, layer_name
            )
        return original(config, layer, layer_name)

    CompressedTensorsMoEMethod.get_moe_method = staticmethod(get_method)
    original_load_weights = apertus.Apertus2KDAForCausalLM.load_weights

    def load_weights(self, weights):
        return original_load_weights(self, remap_packed_experts(weights))

    apertus.Apertus2KDAForCausalLM.load_weights = load_weights
