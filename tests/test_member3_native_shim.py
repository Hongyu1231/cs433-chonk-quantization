"""CPU checks for the checkpoint and kernel-shape contracts of the native shim."""

from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from experiments.chonk_quantization.member_3_performance.native_vllm_shim import (
    member3_native,
    native_conv,
    native_experts,
)
from experiments.chonk_quantization.member_3_performance.pilot import verify_native_log

try:
    import torch
except ImportError:
    torch = None


class CheckpointAliasesTest(unittest.TestCase):
    def test_packed_expert_aliases_leave_scales_and_nonexpert_weights_untouched(self):
        base = "model.layers.4.mlp.experts.21"
        weights = [
            (f"{base}.gate_proj.weight_packed", 1),
            (f"{base}.up_proj.weight_scale", 2),
            ("model.layers.4.mlp.shared_experts.gate_proj.weight_packed", 3),
        ]
        self.assertEqual(
            list(native_experts.remap_packed_experts(weights)),
            [(f"{base}.gate_proj.weight", 1), weights[1], weights[2]],
        )

    def test_expert_log_must_confirm_all_layers_and_expected_stage(self):
        log = "quantization=compressed-tensors\n[member3-native] profile active: moe_experts\n"
        variant = "moe_expert_input-fp4"
        rows = [
            f"[member3-native] moe_experts model.layers.{i}.mlp.experts: w13, 4-bit tiles\n"
            for i in range(39)
        ]
        verify_native_log(log + "".join(rows), variant, False, "moe_experts")
        with self.assertRaisesRegex(ValueError, "39 MoE layers"):
            verify_native_log(log + "".join(rows[:-1]), variant, False, "moe_experts")
        with self.assertRaisesRegex(ValueError, "39 MoE layers"):
            verify_native_log(
                log + "".join(rows), "moe_expert_output-fp4", False, "moe_experts"
            )

    def test_kda_weights_and_scales_are_separate_from_softmax_attention(self):
        source = [
            ("model.layers.0.self_attn.q_proj.weight_scale", 1),
            ("model.layers.0.self_attn.b_proj.weight_packed", 2),
            ("model.layers.3.self_attn.q_proj.weight", 3),
            ("model.layers.0.self_attn.q_conv1d.weight", 4),
        ]
        self.assertEqual(
            list(member3_native.remap_split_projections(source, {0})),
            [
                (
                    "model.layers.0.self_attn.in_proj_qkvgfab.parts.query.weight_scale",
                    1,
                ),
                (
                    "model.layers.0.self_attn.in_proj_qkvgfab.parts.beta.weight_packed",
                    2,
                ),
                source[2],
                source[3],
            ],
        )

    def test_pinned_prefill_and_decode_tap_loads_are_both_replaced(self):
        marker = '@triton.jit(do_not_specialize_on_alignment=["num_cache_lines"])'
        source = (
            marker
            + "\ndef prefill():\n"
            + "".join(
                f"    w_col{i} = tl.load(w_ptrs, mask_w, other=0.0)\n" for i in range(4)
            )
        )
        source += (
            marker
            + "\ndef decode():\n"
            + "".join(
                f"    w_col{i} = tl.load(w_ptrs, mask_w, other=0.0)\n" for i in range(6)
            )
        )
        updated = native_conv.extend_triton_source(source)
        self.assertEqual(updated.count("= _member3_conv_weight("), 10)
        self.assertIn("bits.to(tl.float8e4nv, bitcast=True)", updated)
        compile(updated, "<pinned-conv-fixture>", "exec")
        with self.assertRaisesRegex(ValueError, "expected ten tap loads"):
            native_conv.extend_triton_source(source.replace("w_col5", "w_col55"))


@unittest.skipIf(torch is None, "PyTorch is needed for the CPU padding check")
class KernelShapeTest(unittest.TestCase):
    def test_beta_neutral_padding_and_forward_contract(self):
        class FakeLinear(torch.nn.Module):
            def __init__(self, input_size, output_size, **kwargs):
                super().__init__()
                self.input_size = input_size
                self.output_size = output_size

            def weight_loader(self, param, value):
                param.copy_(value)

            def forward(self, hidden):
                return hidden.new_zeros(hidden.size(0), self.output_size), None

        kimi = SimpleNamespace()
        apertus = SimpleNamespace(
            Apertus2KDAForCausalLM=SimpleNamespace(
                packed_modules_mapping={"qkv_proj": [], "in_proj_qkvgfab": []}
            ),
            remap_kda_checkpoint_keys=lambda weights, _: weights,
        )
        modules = {
            "vllm.model_executor.layers.linear": SimpleNamespace(
                ReplicatedLinear=FakeLinear
            ),
            "vllm.model_executor.layers.mamba.gdn": SimpleNamespace(
                kimi_gdn_linear_attn=kimi
            ),
        }
        with patch.dict(sys.modules, modules):
            member3_native.patch_split_kda(apertus)
        layer = kimi._KimiGDNMergedColumnParallelLinear(
            3584,
            [3584, 3584, 3584, 28, 128],
            replicated_shard_id=4,
            tp_size=1,
            bias=False,
            quant_config=None,
            prefix="model.layers.0.self_attn.in_proj_qkvgfab",
        )
        beta = layer.parts["beta"]
        self.assertEqual(layer(torch.zeros(2, 3584))[0].shape, (2, 10908))
        for width, dtype, fill in (
            (3584, torch.bfloat16, 0),
            (3584, torch.float8_e4m3fn, 0),
            (1792, torch.uint8, 0),
            (112, torch.uint8, 127),
        ):
            with self.subTest(width=width, dtype=dtype):
                original = torch.ones(28, width, dtype=torch.uint8)
                original = (
                    original.view(dtype)
                    if dtype == torch.float8_e4m3fn
                    else original.to(dtype)
                )
                target = torch.empty(128, width, dtype=dtype)
                beta.weight_loader(target, original)
                if dtype == torch.float8_e4m3fn:
                    target = target.view(torch.uint8)
                    original = original.view(torch.uint8)
                self.assertTrue(torch.equal(target[:28], original))
                self.assertTrue(torch.all(target[28:] == fill))

    def test_router_keeps_fp32_logits_and_quantile_balancing_buffer(self):
        class FakeLinear(torch.nn.Module):
            def __init__(self, input_size, output_size, **kwargs):
                super().__init__()
                self.width = output_size
                self.scheme = object()

            def forward(self, hidden):
                return hidden.new_ones(hidden.size(0), self.width), None

        class FakeMoE:
            def __init__(self, quant_config=None, prefix=""):
                self.hidden_size = 3584
                self.n_routed_experts = 256
                self.gate = torch.nn.Module()
                self.gate.register_buffer("qb_beta", torch.arange(256).float())

        apertus = SimpleNamespace(Apertus2MoE=FakeMoE)
        with patch.dict(
            sys.modules,
            {
                "vllm.model_executor.layers.linear": SimpleNamespace(
                    ReplicatedLinear=FakeLinear
                )
            },
        ):
            member3_native.patch_router(apertus)
        orig = FakeMoE()
        config = SimpleNamespace(get_scheme_dict=lambda *args: {"weights": "FP8"})
        quantized = FakeMoE(quant_config=config, prefix="model.layers.4.mlp")
        self.assertNotIsInstance(orig.gate, FakeLinear)
        self.assertIsInstance(quantized.gate, FakeLinear)
        self.assertTrue(torch.equal(orig.gate.qb_beta, quantized.gate.qb_beta))
        logits, _ = quantized.gate(torch.zeros(1, 3584, dtype=torch.bfloat16))
        self.assertEqual(logits.dtype, torch.float32)

    def test_convolution_keeps_all_four_taps_and_their_scales(self):
        fp8 = torch.arange(520, dtype=torch.float32).reshape(130, 4).remainder(8)
        fp8 = fp8.to(torch.float8_e4m3fn).unsqueeze(1)
        scales = torch.tensor([[0.5], [2.0]])
        packed = native_conv.pack_conv_rows(fp8, scales)
        self.assertEqual(tuple(packed.shape), (130, 8))
        self.assertTrue(torch.equal(packed[:, :4], fp8.squeeze(1).view(torch.uint8)))
        decoded_scale = packed[:, 4:].contiguous().view(torch.float32)
        self.assertTrue(torch.all(decoded_scale[:128] == 0.5))
        self.assertTrue(torch.all(decoded_scale[128:] == 2.0))

        mxfp4 = torch.tensor([[0, 1], [16, 17]], dtype=torch.uint8)
        scales = torch.tensor([[127], [128]], dtype=torch.uint8)
        packed = native_conv.pack_conv_rows(mxfp4, scales)
        self.assertEqual(packed.tolist(), [[0, 1, 127, 0], [16, 17, 128, 0]])
        base = "model.layers.0.self_attn.q_conv1d"
        combined = list(
            native_conv.assemble_conv_weights(
                [(base + ".weight_scale", scales), (base + ".weight_packed", mxfp4)],
                {0},
            )
        )
        self.assertEqual(combined[0][0], base + ".weight")
        self.assertTrue(torch.equal(combined[0][1], packed))
