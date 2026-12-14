"""Member 1 RTN exporter/validator on a tiny synthetic Chonk-shaped checkpoint (CPU only)."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from experiments.chonk_quantization.member_1_quantization import rtn
from experiments.chonk_quantization.member_1_quantization.export_checkpoint import (
    export_checkpoint,
    plan_export,
)
from experiments.chonk_quantization.member_1_quantization.safetensors_io import (
    SafetensorsWriter,
    bf16_to_f32,
    f32_to_bf16,
    read_array,
    read_header,
)
from experiments.chonk_quantization.member_1_quantization.validate_checkpoint import (
    validate_checkpoint,
)

MEMBER1 = Path(__file__).resolve().parents[1] / "experiments/chonk_quantization/member_1_quantization"
PROFILE = Path(__file__).resolve().parents[1] / "experiments/chonk_quantization/team/loader_profile.template.yaml"


def _bf16(rng, *shape):
    return f32_to_bf16(rng.standard_normal(shape).astype(np.float32) * 0.02)


def _write_shard(path, tensors):
    layout = [(name, dtype, array.shape) for name, (dtype, array) in tensors.items()]
    writer = SafetensorsWriter(path, layout)
    for name, (_, array) in tensors.items():
        writer.write(name, array)
    writer.close()


def make_checkpoint(root: Path) -> Path:
    rng = np.random.default_rng(0)
    ckpt = root / "source"
    ckpt.mkdir()
    shard1 = {
        "model.embed_tokens.weight": ("BF16", _bf16(rng, 16, 16)),
        "model.layers.0.mlp.gate_up_proj.weight": ("BF16", _bf16(rng, 32, 16)),
        "model.layers.0.mlp.down_proj.weight": ("BF16", _bf16(rng, 16, 16)),
        "model.layers.0.input_layernorm.weight": ("F32", np.ones(16, dtype=np.float32)),
    }
    shard2 = {
        "model.layers.1.mlp.gate.weight": ("BF16", _bf16(rng, 4, 16)),
        "model.layers.1.mlp.latent_down_proj.weight": ("BF16", _bf16(rng, 8, 16)),
        "model.layers.1.mlp.experts.gate_up_proj": ("BF16", _bf16(rng, 4, 16, 8)),
        "model.layers.1.mlp.experts.down_proj": ("BF16", _bf16(rng, 4, 8, 8)),
        "model.layers.1.mlp.shared_experts.down_proj.weight": ("BF16", _bf16(rng, 16, 8)),
        "lm_head.weight": ("BF16", _bf16(rng, 16, 16)),
    }
    # One all-zero expert must not produce a zero scale.
    shard2["model.layers.1.mlp.experts.down_proj"][1][2] = 0
    weight_map = {}
    for name, tensors in (("model-00001-of-00002.safetensors", shard1),
                          ("model-00002-of-00002.safetensors", shard2)):
        _write_shard(ckpt / name, tensors)
        weight_map.update(dict.fromkeys(tensors, name))
    (ckpt / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (ckpt / "config.json").write_text(json.dumps({"model_type": "apertus2", "dtype": "bfloat16"}))
    (ckpt / "tokenizer.json").write_text("{}")
    manifest = {
        "artifact_id": "test-hf-bf16",
        "artifact_kind": "hf",
        "checkpoint": {"path": str(ckpt)},
        "source_checkpoint": {"revision": "test"},
        "tokenizer": {"path": str(ckpt / "tokenizer.json"), "sha256": None, "bos_policy": None},
        "quantization": {"method": "none"},
    }
    path = root / "source.json"
    path.write_text(json.dumps(manifest))
    return path


def make_recipe(root: Path, variant: str, **overrides) -> Path:
    recipe = yaml.safe_load((MEMBER1 / f"recipe.{variant}.yaml").read_text(encoding="utf-8"))
    recipe["source_checkpoint"] = None
    if variant == "int4":
        recipe["quantization"]["group_size"] = 8
    recipe.update(overrides)
    path = root / f"recipe.{variant}.yaml"
    path.write_text(yaml.safe_dump(recipe))
    return path


class PackingTest(unittest.TestCase):
    def test_pack_layout_matches_compressed_tensors(self):
        codes = np.array([[-8, -7, 0, 1, 2, 3, 6, 7, 5]], dtype=np.int8)
        packed = rtn.pack_int32(codes, 4)
        self.assertEqual(packed.shape, (1, 2))
        # Codes offset by 8, lane j at bits 4j; padding lanes hold zero.
        expected = sum(((int(c) + 8) << (4 * j)) for j, c in enumerate(codes[0, :8]))
        self.assertEqual(int(packed.view(np.uint32)[0, 0]), expected)
        np.testing.assert_array_equal(rtn.unpack_int32(packed, 4, 9), codes)

    def test_int8_roundtrip_and_error_bound(self):
        rng = np.random.default_rng(1)
        weight = bf16_to_f32(_bf16(rng, 6, 32))
        for bits, group in ((8, None), (4, 8)):
            codes, scale = rtn.quantize(weight, bits, group)
            np.testing.assert_array_equal(rtn.unpack_int32(rtn.pack_int32(codes, bits), bits, 32), codes)
            step = np.repeat(bf16_to_f32(scale), 32 // scale.shape[1], axis=1)
            self.assertLessEqual(np.max(np.abs(rtn.dequantize(codes, scale) - weight) / step), 0.5 + 1e-6)

    def test_bf16_rounding_is_nearest_even(self):
        values = np.array([1.0, 1.00390625, 1.01171875, -2.5], dtype=np.float32)
        np.testing.assert_array_equal(bf16_to_f32(f32_to_bf16(values)), [1.0, 1.0, 1.015625, -2.5])


class ExportValidateTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.source = make_checkpoint(self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def _export(self, variant):
        out = self.root / f"out-{variant}"
        artifact = export_checkpoint(self.source, make_recipe(self.root, variant), out)
        return out, artifact

    def test_int8_and_int4_export_validate(self):
        for variant, bits in (("int8", 8), ("int4", 4)):
            with self.subTest(variant=variant):
                out, artifact_path = self._export(variant)
                artifact = json.loads(artifact_path.read_text())
                self.assertEqual(artifact["status"], "unverified")
                self.assertEqual(artifact["quantization"]["weight_dtype"], f"int{bits}")
                tensors, _ = read_header(out / "weights/model-00002-of-00002.safetensors")
                self.assertIn("model.layers.1.mlp.experts.gate_up_proj.weight_packed", tensors)
                self.assertIn("model.layers.1.mlp.gate.weight", tensors)  # router untouched
                self.assertIn("model.layers.1.mlp.latent_down_proj.weight", tensors)
                self.assertNotIn("model.layers.1.mlp.experts.down_proj", tensors)
                config = json.loads((out / "weights/config.json").read_text())
                weights = config["quantization_config"]["config_groups"]["group_0"]["weights"]
                self.assertEqual(weights["num_bits"], bits)
                # Pinned vLLM 0.28 INT8 MoE requires -1 (not null) for per-channel.
                self.assertEqual(weights["group_size"], -1 if bits == 8 else 8)
                self.assertTrue((out / "weights/tokenizer.json").is_file())
                inventory = json.loads((out / "inventory.json").read_text())
                self.assertEqual(inventory["quantized_tensor_count"], 5)
                self.assertLess(inventory["tensor_bytes"], inventory["source_tensor_bytes"])

                report = json.loads(validate_checkpoint(artifact_path, PROFILE, out / "validation", 0).read_text())
                statuses = {c["check"]: c["status"] for c in report["checks"]}
                self.assertEqual(report["static_check"], "passed", report["checks"])
                self.assertTrue(all(statuses[k] == "passed" for k in
                                    ("manifest", "hashes", "config", "structure", "coverage", "numerics")))
                self.assertEqual(report["capabilities"]["generation"], "not_run")

    def test_validator_detects_tampering(self):
        out, artifact_path = self._export("int4")
        shard = out / "weights/model-00002-of-00002.safetensors"
        info = read_header(shard)[0]["model.layers.1.mlp.experts.down_proj.weight_scale"]
        scale = np.array(read_array(shard, info))
        scale[0, 0, 0] = f32_to_bf16(np.array([1.0], dtype=np.float32))[0]
        with shard.open("r+b") as handle:
            handle.seek(info.start)
            handle.write(scale.tobytes())
        report = json.loads(validate_checkpoint(artifact_path, PROFILE, out / "validation", 0).read_text())
        failed = {c["check"] for c in report["checks"] if c["status"] == "failed"}
        self.assertEqual(report["static_check"], "failed")
        self.assertTrue({"hashes", "numerics"} <= failed)

    def test_guards(self):
        with self.assertRaisesRegex(ValueError, "draft"):
            export_checkpoint(self.source, make_recipe(self.root, "int8", status="draft"), self.root / "a")
        existing = self.root / "exists"
        existing.mkdir()
        with self.assertRaisesRegex(ValueError, "already exists"):
            export_checkpoint(self.source, make_recipe(self.root, "int8"), existing)
        recipe = yaml.safe_load(make_recipe(self.root, "int4").read_text())
        recipe["quantization"]["group_size"] = 5
        bad = self.root / "bad.yaml"
        bad.write_text(yaml.safe_dump(recipe))
        with self.assertRaisesRegex(ValueError, "not divisible"):
            export_checkpoint(self.source, bad, self.root / "b")
        self.assertFalse((self.root / "b").exists())

    def test_plan_only_reads_headers(self):
        plan = json.loads(plan_export(self.source, make_recipe(self.root, "int4"), self.root / "plan").read_text())
        self.assertEqual(plan["quantized_tensor_count"], 5)
        patterns = plan["quantized_tensor_patterns"]
        self.assertEqual(patterns["model.layers.N.mlp.experts.gate_up_proj"]["count"], 1)
        self.assertFalse((self.root / "plan/weights").exists())


if __name__ == "__main__":
    unittest.main()
