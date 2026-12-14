"""Packed KDA convolution weights and in-kernel decoding for pinned vLLM."""

import re
import sys

CONV_TENSOR = re.compile(
    r"^(?P<parent>(?:.*\.)?layers\.(?P<layer>\d+)\.self_attn\.)"
    r"(?P<leaf>[qkv]_conv1d)\.(?P<parameter>weight|weight_packed|weight_scale)$"
)
WEIGHT_LOAD = re.compile(r"w_col(\d) = tl\.load\(w_ptrs, mask_w, other=0\.0\)")

TRITON_WEIGHT = """
@triton.jit
def _member3_conv_weight(
    w_base, mask, column: tl.constexpr, stride_dim: tl.constexpr,
    stride_width: tl.constexpr,
):
    if w_base.dtype.element_ty == tl.uint8:
        if stride_dim == 8:  # FP8 taps followed by one FP32 row scale
            bits = tl.load(w_base + column, mask, other=0)
            scale = tl.load((w_base + 4).to(tl.pointer_type(tl.float32)), mask, other=0)
            return bits.to(tl.float8e4nv, bitcast=True).to(tl.float32) * scale
        else:  # MXFP4 taps in two bytes followed by one E8M0 row scale
            bits = tl.load(w_base + column // 2, mask, other=0)
            nibble = (bits >> ((column % 2) * 4)) & 15
            exponent = (nibble >> 1) & 3
            half = (nibble & 1).to(tl.float32) * 0.5
            magnitude = tl.where(exponent == 0, half, (1 + half) * tl.exp2(exponent.to(tl.float32) - 1))
            signed = tl.where((nibble & 8) == 0, magnitude, -magnitude)
            scale = tl.load(w_base + 2, mask, other=127)
            return signed * tl.exp2(scale.to(tl.float32) - 127.0)
    else:
        return tl.load(w_base + column * stride_width, mask, other=0.0)


"""


def extend_triton_source(source):
    """Preserve the pinned prefill/decode algorithms, replacing only tap loads."""
    marker = '@triton.jit(do_not_specialize_on_alignment=["num_cache_lines"])'
    if source.count(marker) != 2:
        raise ValueError("unexpected KDA convolution kernel definitions")
    updated, count = WEIGHT_LOAD.subn(
        r"w_col\1 = _member3_conv_weight(w_base, mask_w, \1, stride_w_dim, stride_w_width)",
        source,
    )
    if count != 10:
        raise ValueError(f"expected ten tap loads in the pinned runtime, found {count}")
    return updated.replace(marker, TRITON_WEIGHT + marker, 1)


def pack_conv_rows(weight, scale):
    """Pack four taps and their scale per row, preserving the stored values."""
    import torch

    rows = weight.shape[0]
    if weight.dtype == torch.float8_e4m3fn:
        if weight.shape != (rows, 1, 4) or scale.shape != ((rows + 127) // 128, 1):
            raise ValueError("unexpected FP8 convolution tensor shape")
        expanded = scale.to(torch.float32).repeat_interleave(128, dim=0)[:rows]
        return torch.cat(
            (
                weight.reshape(rows, 4).contiguous().view(torch.uint8),
                expanded.contiguous().view(torch.uint8),
            ),
            dim=1,
        )
    if (
        weight.dtype == torch.uint8
        and weight.shape == (rows, 2)
        and scale.shape == (rows, 1)
    ):
        return torch.cat(
            (weight, scale.view(torch.uint8), weight.new_zeros((rows, 1))),
            dim=1,
        )
    raise ValueError("unexpected packed MXFP4 convolution tensor")


def assemble_conv_weights(weights, layers):
    """Coalesce each original leaf with its scale before the pinned shard mapper."""
    import torch

    pending = {}
    for name, tensor in weights:
        match = CONV_TENSOR.fullmatch(name)
        if not match or int(match["layer"]) not in layers:
            yield name, tensor
            continue
        parameter = match["parameter"]
        if parameter == "weight" and tensor.dtype != torch.float8_e4m3fn:
            yield name, tensor
            continue
        key = f"{match['parent']}{match['leaf']}"
        pieces = pending.setdefault(key, {})
        pieces["scale" if parameter == "weight_scale" else "weight"] = tensor
        if len(pieces) == 2:
            yield f"{key}.weight", pack_conv_rows(pieces["weight"], pieces["scale"])
            del pending[key]
    if pending:
        raise ValueError(
            f"missing packed KDA convolution weight or scale: {sorted(pending)[:3]}"
        )


def patch_convolution(apertus):
    import torch
    from vllm.model_executor.utils import set_weight_attrs

    init = apertus.Apertus2KDAAttention.__init__
    original_remap = apertus.remap_kda_checkpoint_keys

    def initialize(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if (
            self.tp_size != 1
            or self.local_projection_size != 3584
            or self.conv_size != 4
        ):
            raise ValueError(
                "the packed convolution profile requires Chonk 120B and TP=1"
            )
        if self.quant_config is None:
            return
        scheme = self.quant_config.get_scheme_dict(self.conv1d, f"{self.prefix}.conv1d")
        if not scheme:
            return
        width = 8 if scheme["weights"].num_bits == 8 else 4
        rows = 3 * self.local_projection_size
        storage = self.conv1d.weight.new_empty((rows, width), dtype=torch.uint8)
        self.conv1d.weight = torch.nn.Parameter(
            storage[:, :4].unsqueeze(1), requires_grad=False
        )

        def load_shard(param, incoming, loaded_shard_id=None):
            shard_id = loaded_shard_id
            if shard_id is None:
                shard_id = getattr(incoming, "shard_id", None)
            if shard_id not in (0, 1, 2) or incoming.shape != (
                self.local_projection_size,
                width,
            ):
                raise ValueError("invalid packed KDA convolution shard")
            packed = param.as_strided((rows, width), (width, 1))
            packed.narrow(
                0, shard_id * self.local_projection_size, self.local_projection_size
            ).copy_(incoming)

        set_weight_attrs(self.conv1d.weight, {"weight_loader": load_shard})
        print(
            f"[member3-native] kda_convolution {self.prefix}: packed {width}-byte rows",
            file=sys.stderr,
            flush=True,
        )

    def remap(weights, layers):
        return original_remap(assemble_conv_weights(weights, layers), layers)

    apertus.Apertus2KDAAttention.__init__ = initialize
    apertus.remap_kda_checkpoint_keys = remap
