"""Experimental weight-only adapters for the pinned Apertus2 vLLM model.

Use the same profile on a BF16 control and its candidates. These adapters change
the BF16 serving implementation and require a separate matched control.
"""

import inspect
import re
import sys

KDA_LEAVES = {
    "q_proj": "query",
    "k_proj": "key",
    "v_proj": "value",
    "b_proj": "beta",
    "f_a_proj": "decay",
}
KDA_PARAMETER = re.compile(
    r"^(?P<parent>(?:.*\.)?layers\.(?P<layer>\d+)\.self_attn\.)"
    r"(?P<leaf>q_proj|k_proj|v_proj|b_proj|f_a_proj)"
    r"\.(?P<parameter>weight|weight_scale|weight_packed)$"
)


def remap_split_projections(weights, kda_layers):
    """Route original weight and scale names without touching full attention."""
    for name, tensor in weights:
        match = KDA_PARAMETER.fullmatch(name)
        if match and int(match["layer"]) in kda_layers:
            projection = KDA_LEAVES[match["leaf"]]
            name = f"{match['parent']}in_proj_qkvgfab.parts.{projection}.{match['parameter']}"
        yield name, tensor


def patch_split_kda(apertus):
    import torch
    from torch import nn
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.layers.mamba.gdn import kimi_gdn_linear_attn as kimi

    class BetaLinear(ReplicatedLinear):
        def __init__(self, input_size, logical_width, **kwargs):
            self.logical_width = logical_width
            # Both supported Marlin formats can use N=128. Slice back to 28
            # router heads before the KDA core sees the unpadded output.
            super().__init__(input_size, 128, **kwargs)

        def weight_loader(self, param, loaded_weight):
            if param.shape != loaded_weight.shape:
                if (
                    loaded_weight.ndim != 2
                    or loaded_weight.shape[0] != self.logical_width
                    or param.shape[1:] != loaded_weight.shape[1:]
                    or param.shape[0] != 128
                ):
                    raise ValueError(
                        f"unexpected KDA beta parameter: {tuple(loaded_weight.shape)}"
                        f" -> {tuple(param.shape)}"
                    )
                scale = (
                    loaded_weight.dtype == torch.uint8
                    and loaded_weight.shape[1] == self.input_size // 32
                )
                # Writing through an integer view also supports FP8 checkpoint
                # tensors on CPU, where float8 padding operators can be absent.
                if loaded_weight.dtype == torch.float8_e4m3fn:
                    padded = torch.zeros(
                        param.shape, dtype=torch.uint8, device=loaded_weight.device
                    )
                    padded[: self.logical_width].copy_(loaded_weight.view(torch.uint8))
                    loaded_weight = padded.view(loaded_weight.dtype)
                else:
                    padded = loaded_weight.new_full(param.shape, 127 if scale else 0)
                    padded[: self.logical_width].copy_(loaded_weight)
                    loaded_weight = padded
            super().weight_loader(param, loaded_weight)

        def forward(self, hidden_states):
            output, bias = super().forward(hidden_states)
            return output[..., : self.logical_width], bias

    class SplitKdaInput(nn.Module):
        def __init__(
            self,
            input_size,
            output_sizes,
            *,
            replicated_shard_id,
            tp_size,
            bias,
            quant_config,
            prefix,
        ):
            super().__init__()
            if (
                tp_size != 1
                or bias
                or replicated_shard_id != 4
                or tuple(output_sizes) != (3584, 3584, 3584, 28, 128)
                or input_size != 3584
                or not prefix.endswith(".in_proj_qkvgfab")
            ):
                raise ValueError("the split KDA profile requires Chonk 120B and TP=1")
            parent = prefix.rsplit(".", 1)[0]
            self.parts = nn.ModuleDict(
                {
                    name: (BetaLinear if leaf == "b_proj" else ReplicatedLinear)(
                        input_size,
                        width,
                        bias=False,
                        quant_config=quant_config,
                        prefix=f"{parent}.{leaf}",
                    )
                    for (leaf, name), width in zip(KDA_LEAVES.items(), output_sizes)
                }
            )
            for name, layer in self.parts.items():
                if scheme := getattr(layer, "scheme", None):
                    print(
                        f"[member3-native] kda_split {parent}.{name}: {type(scheme).__name__}",
                        file=sys.stderr,
                        flush=True,
                    )

        def forward(self, hidden_states):
            outputs = [layer(hidden_states)[0] for layer in self.parts.values()]
            return torch.cat(outputs, dim=-1), None

    original_remap = apertus.remap_kda_checkpoint_keys
    kimi._KimiGDNMergedColumnParallelLinear = SplitKdaInput

    def remap(weights, kda_layers):
        return original_remap(remap_split_projections(weights, kda_layers), kda_layers)

    apertus.remap_kda_checkpoint_keys = remap
    model = apertus.Apertus2KDAForCausalLM
    model.packed_modules_mapping = {
        key: value
        for key, value in model.packed_modules_mapping.items()
        if key != "in_proj_qkvgfab"
    }


def patch_router(apertus):
    from vllm.model_executor.layers.linear import ReplicatedLinear

    class QuantizedRouter(ReplicatedLinear):
        def forward(self, hidden_states):
            result, bias = super().forward(hidden_states)
            # Apertus2's QB routing selection expects FP32 logits.
            return result.float(), bias

    init = apertus.Apertus2MoE.__init__
    signature = inspect.signature(init)

    def initialize(self, *args, **kwargs):
        init(self, *args, **kwargs)
        params = signature.bind(self, *args, **kwargs)
        params.apply_defaults()
        config = params.arguments["quant_config"]
        prefix = f"{params.arguments['prefix']}.gate"
        if config is None or config.get_scheme_dict(self.gate, prefix) is None:
            return
        gate = QuantizedRouter(
            self.hidden_size,
            self.n_routed_experts,
            bias=False,
            quant_config=config,
            prefix=prefix,
        )
        gate.register_buffer("qb_beta", self.gate.qb_beta)
        if getattr(gate, "scheme", None) is None:
            raise RuntimeError(f"{prefix}: router quantization did not select a scheme")
        self.gate = gate
        print(
            f"[member3-native] moe_router {prefix}: {type(gate.scheme).__name__}",
            file=sys.stderr,
            flush=True,
        )

    apertus.Apertus2MoE.__init__ = initialize


def patch_model(apertus, profile):
    if profile == "kda_convolution":
        from native_conv import patch_convolution

        patch_convolution(apertus)
    elif profile == "moe_experts":
        from native_experts import patch_experts

        patch_experts(apertus)
    else:
        profiles = {"kda_split": patch_split_kda, "moe_router": patch_router}
        profiles[profile](apertus)
    print(f"[member3-native] profile active: {profile}", file=sys.stderr, flush=True)
