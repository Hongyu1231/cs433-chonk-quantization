"""CPU-only contract tests for the 18 canonical Chonk weight groups."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from experiments.chonk_quantization.weight_groups import (
    GROUPS,
    get_group,
    group_for_tensor,
    select_group,
)

ROOT = Path(__file__).parents[1]
GROUPED_CONFIGS = ROOT / "experiments/chonk_quantization/configs/grouped_fp"
FULL_TYPES = ("full_attention",) * 4
KDA_TYPES = ("linear_attention",) * 4


class ChonkWeightGroupsTest(unittest.TestCase):
    def test_catalogue_has_exactly_18_unique_groups(self) -> None:
        ids = [group.id for group in GROUPS]
        self.assertEqual(len(ids), 18)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(get_group("attention_qkv").family, "attention")
        self.assertEqual(get_group("kda_qkv").family, "kda")

    def test_all_grouped_configs_are_the_36_plus_baseline_matrix(self) -> None:
        files = sorted(GROUPED_CONFIGS.glob("*.json"))
        self.assertEqual(len(files), 37)
        configs = [json.loads(path.read_text(encoding="utf-8")) for path in files]
        self.assertEqual(sum(config["group_id"] is None for config in configs), 1)
        self.assertEqual(
            {config["group_id"] for config in configs if config["group_id"] is not None},
            {group.id for group in GROUPS},
        )
        for config in configs:
            self.assertEqual(config["schema_version"], 1)
            self.assertEqual(config["activation_dtype"], "bfloat16")
            self.assertEqual(config["status"], "unverified")
            self.assertEqual(config["source_revision"], "base-iter-0059604")
            if config["group_id"] is None:
                self.assertEqual(config["variant_id"], "baseline-bf16")
                self.assertEqual(config["precision"], "bf16")
                self.assertEqual(config["weight_format"], "bf16")
            else:
                self.assertIn(config["precision"], {"fp8", "fp4"})
                self.assertEqual(
                    config["variant_id"], f'{config["group_id"]}-{config["precision"]}'
                )
                expected_format = {
                    "fp8": "fp8_e4m3fn",
                    "fp4": "mxfp4_e2m1",
                }[config["precision"]]
                self.assertEqual(config["weight_format"], expected_format)

    def test_same_qkv_leaf_is_disambiguated_by_layer_schedule(self) -> None:
        for leaf in ("q_proj", "k_proj", "v_proj"):
            name = f"model.layers.0.self_attn.{leaf}.weight"
            with self.subTest(leaf=leaf):
                self.assertEqual(group_for_tensor(name, FULL_TYPES), "attention_qkv")
                self.assertEqual(group_for_tensor(name, KDA_TYPES), "kda_qkv")
                self.assertTrue(select_group("attention_qkv", name, FULL_TYPES))
                self.assertFalse(select_group("attention_qkv", name, KDA_TYPES))

    def test_moe_groups_and_router_beta_exclusion(self) -> None:
        self.assertEqual(
            group_for_tensor("model.layers.2.mlp.shared_experts.gate_up_proj.weight", FULL_TYPES),
            "moe_shared_input",
        )
        self.assertEqual(
            group_for_tensor("model.layers.2.mlp.shared_experts.down_proj.weight", FULL_TYPES),
            "moe_shared_output",
        )
        self.assertEqual(
            group_for_tensor("model.layers.2.mlp.experts.17.gate_proj.weight", FULL_TYPES),
            "moe_expert_input",
        )
        self.assertEqual(
            group_for_tensor("model.layers.2.mlp.experts.17.up_proj.weight", FULL_TYPES),
            "moe_expert_input",
        )
        self.assertEqual(
            group_for_tensor("model.layers.2.mlp.experts.17.down_proj.weight", FULL_TYPES),
            "moe_expert_output",
        )
        self.assertEqual(
            group_for_tensor("model.layers.2.mlp.latent_down_proj.weight", FULL_TYPES),
            "moe_latent_down",
        )
        self.assertEqual(
            group_for_tensor("model.layers.2.mlp.latent_up_proj.weight", FULL_TYPES),
            "moe_latent_up",
        )
        self.assertEqual(
            group_for_tensor("model.layers.2.mlp.gate.weight", FULL_TYPES), "moe_router"
        )
        self.assertIsNone(
            group_for_tensor("model.layers.2.mlp.gate.qb_beta.weight", FULL_TYPES)
        )

    def test_attention_and_kda_groups_are_layer_specific(self) -> None:
        full_names = {
            "attention_output": "model.layers.0.self_attn.o_proj.weight",
            "attention_gate": "model.layers.0.self_attn.g_proj.weight",
        }
        for group_id, name in full_names.items():
            with self.subTest(group_id=group_id):
                self.assertEqual(group_for_tensor(name, FULL_TYPES), group_id)
                expected_kda = "kda_output" if group_id == "attention_output" else None
                self.assertEqual(group_for_tensor(name, KDA_TYPES), expected_kda)

        kda_names = {
            "kda_qkv": "model.layers.0.self_attn.q_proj.weight",
            "kda_beta": "model.layers.0.self_attn.b_proj.weight",
            "kda_decay_input": "model.layers.0.self_attn.f_a_proj.weight",
            "kda_decay_output": "model.layers.0.self_attn.f_b_proj.weight",
            "kda_gate_input": "model.layers.0.self_attn.g_a_proj.weight",
            "kda_gate_output": "model.layers.0.self_attn.g_b_proj.weight",
            "kda_output": "model.layers.0.self_attn.o_proj.weight",
            "kda_convolution": "model.layers.0.self_attn.q_conv1d.weight",
        }
        for group_id, name in kda_names.items():
            with self.subTest(group_id=group_id):
                self.assertEqual(group_for_tensor(name, KDA_TYPES), group_id)
                expected_attention = (
                    "attention_qkv" if group_id == "kda_qkv" else
                    "attention_output" if group_id == "kda_output" else None
                )
                self.assertEqual(group_for_tensor(name, FULL_TYPES), expected_attention)
        for leaf in ("k_proj", "v_proj", "k_conv1d", "v_conv1d"):
            expected = "kda_qkv" if leaf.endswith("_proj") else "kda_convolution"
            name = f"model.layers.0.self_attn.{leaf}.weight"
            with self.subTest(leaf=leaf):
                self.assertEqual(group_for_tensor(name, KDA_TYPES), expected)
                expected_attention = "attention_qkv" if expected == "kda_qkv" else None
                self.assertEqual(group_for_tensor(name, FULL_TYPES), expected_attention)

    def test_only_weight_leaves_are_candidates(self) -> None:
        for name in (
            "model.layers.0.self_attn.q_proj.bias",
            "model.layers.0.self_attn.g_b_proj.bias",
            "model.layers.0.self_attn.norm.weight",
            "model.layers.0.mlp.gate.qb_beta",
            "model.embed_tokens.weight",
            "lm_head.weight",
        ):
            with self.subTest(name=name):
                self.assertIsNone(group_for_tensor(name, FULL_TYPES))

    def test_invalid_or_missing_layer_schedule_fails_closed(self) -> None:
        with self.assertRaises((TypeError, ValueError)):
            group_for_tensor("model.layers.0.self_attn.q_proj.weight", [])
        with self.assertRaises(ValueError):
            group_for_tensor("model.layers.0.self_attn.q_proj.weight", ("sliding_attention",))
        with self.assertRaises(ValueError):
            group_for_tensor("model.layers.4.self_attn.q_proj.weight", FULL_TYPES)
        with self.assertRaises(ValueError):
            group_for_tensor("model.layers.bad.self_attn.q_proj.weight", FULL_TYPES)
        with self.assertRaises(KeyError):
            select_group("not-a-group", "model.layers.0.self_attn.q_proj.weight", FULL_TYPES)


if __name__ == "__main__":
    unittest.main()
