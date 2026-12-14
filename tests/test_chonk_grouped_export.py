"""End-to-end Member 1 export checks on all 18 groups, including KDA convs."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.chonk_quantization.member_1_quantization.export_grouped import (
    export_variant,
    target_patterns,
    variant_spec,
)
from experiments.chonk_quantization.member_1_quantization.safetensors_io import (
    SafetensorsWriter,
    f32_to_bf16,
    file_sha256,
    read_header,
)
from experiments.chonk_quantization.member_1_quantization.validate_float_checkpoint import (
    validate_float_checkpoint,
)
from experiments.chonk_quantization.member_1_quantization.weight_bank import (
    build_bank,
    inspect_source,
    load_bank,
    source_plan,
)
from experiments.chonk_quantization.weight_groups import GROUPS


def make_source(root: Path) -> Path:
    checkpoint = root / "source"
    checkpoint.mkdir()
    rng = np.random.default_rng(433)
    tensors = {}

    def weight(name: str, shape: tuple = (4, 32), dtype: str = "BF16") -> None:
        value = rng.normal(0, 0.04, shape).astype(np.float32)
        tensors[name] = (dtype, f32_to_bf16(value) if dtype == "BF16" else value)

    for name in ("gate_proj", "up_proj", "down_proj"):
        weight(f"model.layers.0.mlp.shared_experts.{name}.weight")
        for expert in (0, 1):
            weight(f"model.layers.0.mlp.experts.{expert}.{name}.weight")
    for name in ("gate", "latent_down_proj", "latent_up_proj"):
        weight(f"model.layers.0.mlp.{name}.weight")
    for name in ("q_proj", "k_proj", "v_proj", "g_proj", "o_proj"):
        weight(f"model.layers.0.self_attn.{name}.weight")
    for name in ("q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj", "o_proj"):
        weight(f"model.layers.1.self_attn.{name}.weight")
    for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
        weight(f"model.layers.1.self_attn.{name}.weight", (4, 1, 4))
    weight("model.layers.0.mlp.gate.qb_beta", (4,), "F32")
    weight("model.layers.1.self_attn.A_log", (4,), "F32")
    weight("model.layers.1.self_attn.dt_bias", (4,), "F32")
    weight("model.layers.1.self_attn.o_norm.weight", (4,))
    weight("model.layers.1.self_attn.g_b_proj.bias", (4,))
    weight("model.layers.0.mlp.gate_up_proj.weight")  # Dense MLP is outside Allen's groups.
    weight("model.embed_tokens.weight")
    weight("lm_head.weight")
    shard = checkpoint / "model.safetensors"
    writer = SafetensorsWriter(shard, [(name, dtype, value.shape) for name, (dtype, value) in tensors.items()])
    for name, (_, value) in tensors.items():
        writer.write(name, value)
    writer.close()
    (checkpoint / "config.json").write_text(json.dumps({"model_type": "apertus2", "dtype": "bfloat16",
                                                      "num_hidden_layers": 2,
                                                      "layer_types": ["full_attention", "linear_attention"]}))
    (checkpoint / "tokenizer.json").write_text("{}")
    manifest = {"artifact_kind": "hf", "artifact_id": "synthetic-bf16",
                "checkpoint": {"path": str(checkpoint)}, "quantization": {"method": "none"},
                "source_checkpoint": {"revision": "base-iter-0059604", "training_tokens_verified": False}}
    path = root / "source.json"
    path.write_text(json.dumps(manifest))
    return path


class GroupedExportTest(unittest.TestCase):
    def setUp(self):
        producer = patch("experiments.chonk_quantization.member_1_quantization.export_grouped._producer",
                         return_value={"git_commit": "0" * 40, "dirty": True, "source_snapshot_sha256": None})
        producer.start()
        self.addCleanup(producer.stop)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = make_source(self.root)

    def test_all_37_real_artifacts_validate_and_preserve_source(self):
        original = file_sha256(self.root / "source/model.safetensors")
        bank = build_bank(self.source, self.root / "bank")
        variants = [(None, "bf16")] + [(group.id, precision) for group in GROUPS for precision in ("fp8", "fp4")]
        self.assertEqual(len(variants), 37)
        for ordinal, (group, precision) in enumerate(variants):
            with self.subTest(group=group, precision=precision):
                output = self.root / f"artifact-{ordinal}"
                artifact = export_variant(bank, output, group, precision)
                report = validate_float_checkpoint(artifact, self.root / f"validation-{ordinal}", samples=0)
                data = json.loads(report.read_text())
                self.assertEqual(data["status"], "passed", data["failures"])
                manifest = json.loads(artifact.read_text())
                self.assertEqual(manifest["validation"]["generation"], "not_run")
                self.assertEqual(manifest["quantization"]["changed_group_count"], 0 if group is None else 1)
                self.assertEqual(manifest["status"], "unverified")
                index = json.loads((output / "weights/model.safetensors.index.json").read_text())
                if precision == "fp8":
                    dtypes = {info.dtype for path in (output / "weights").glob("fp8-*.safetensors")
                              for info in read_header(path)[0].values()}
                    self.assertEqual(dtypes, {"F8_E4M3", "F32"})
                if precision == "fp4":
                    selected = [name for name in index["weight_map"] if name.endswith("weight_packed")]
                    self.assertTrue(selected)
        self.assertEqual(file_sha256(self.root / "source/model.safetensors"), original)

    def test_plan_only_reads_headers_and_counts_all_groups(self):
        plan = source_plan(inspect_source(self.source))
        self.assertEqual(plan["configuration_count"], 37)
        self.assertEqual(plan["weight_group_count"], 18)
        self.assertTrue(all(entry["tensor_count"] > 0 for entry in plan["groups"]))
        self.assertCountEqual(self.root.iterdir(), [self.root / "source", self.source])

    def test_rejects_missing_group_and_overwrite(self):
        config_path = self.root / "source/config.json"
        config = json.loads(config_path.read_text())
        config["layer_types"] = ["full_attention", "full_attention"]
        config_path.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "missing required weight groups"):
            build_bank(self.source, self.root / "bank")
        self.assertFalse((self.root / "bank").exists())

    def test_quantized_tampering_is_detected(self):
        bank = build_bank(self.source, self.root / "bank")
        artifact = export_variant(bank, self.root / "artifact", "attention_qkv", "fp8")
        shard = next((self.root / "artifact/weights").glob("fp8-*.safetensors"))
        with shard.open("r+b") as handle:
            handle.seek(-1, 2)
            value = handle.read(1)[0]
            handle.seek(-1, 2)
            handle.write(bytes([value ^ 1]))
        report = validate_float_checkpoint(artifact, self.root / "bad-validation", samples=0)
        data = json.loads(report.read_text())
        self.assertEqual(data["status"], "failed")
        self.assertTrue(any("hash mismatch" in entry for entry in data["failures"]))

    def test_shared_shards_use_same_physical_files(self):
        bank = build_bank(self.source, self.root / "bank")
        artifact = export_variant(bank, self.root / "artifact", "moe_router", "fp4")
        inventory = json.loads((artifact.parent / "inventory.json").read_text())
        shared = [part for part in inventory["shards"] if part["shared"]]
        self.assertTrue(shared)
        self.assertTrue(all((artifact.parent / "weights" / part["file"]).samefile(bank.parent / part["file"])
                            for part in shared))
        with self.assertRaisesRegex(ValueError, "new directory"):
            export_variant(bank, self.root / "artifact", "moe_router", "fp4")
        self.assertEqual(load_bank(bank)["status"], "complete")

    def test_expert_selectors_are_compact_and_do_not_match_output(self):
        import re
        patterns = target_patterns([{"name": f"model.layers.{layer}.mlp.experts.{expert}.gate_proj.weight"}
                                    for layer in (3, 4) for expert in range(16)])
        self.assertEqual(len(patterns), 1)
        regex = re.compile(patterns[0].removeprefix("re:"))
        self.assertIsNotNone(regex.fullmatch("model.layers.3.mlp.experts.15.gate_proj"))
        self.assertIsNone(regex.fullmatch("model.layers.3.mlp.experts.15.down_proj"))

    def test_baseline_and_precision_must_agree(self):
        for group, precision in ((None, "fp8"), ("moe_router", "bf16"), ("moe_router", "int4")):
            with self.subTest(group=group, precision=precision), self.assertRaises(ValueError):
                variant_spec(group, precision)

    def test_source_revision_cannot_silently_change(self):
        data = json.loads(self.source.read_text())
        data["source_checkpoint"]["revision"] = "another-checkpoint"
        self.source.write_text(json.dumps(data))
        bank = build_bank(self.source, self.root / "bank")
        with self.assertRaisesRegex(ValueError, "Source revision"):
            export_variant(bank, self.root / "artifact", "moe_router", "fp8")
        self.assertFalse((self.root / "artifact").exists())


if __name__ == "__main__":
    unittest.main()
