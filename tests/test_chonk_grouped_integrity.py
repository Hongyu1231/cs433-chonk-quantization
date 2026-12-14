"""Integrity and resume checks for the grouped Member 1 export."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from experiments.chonk_quantization.member_1_quantization.run_grouped_export import (
    run_sweep,
)
from experiments.chonk_quantization.member_1_quantization.weight_bank import (
    build_bank,
    load_bank,
    verify_bank,
)
from tests.test_chonk_grouped_export import make_source


class GroupedIntegrityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = make_source(self.root)

    def _bank(self) -> Path:
        return build_bank(self.source, self.root / "bank")

    def test_verify_bank_rejects_same_size_corruption(self) -> None:
        bank_path = self._bank()
        bank = load_bank(bank_path)
        shard = bank_path.parent / bank["shards"][0]["file"]
        with shard.open("r+b") as handle:
            handle.seek(0)
            value = handle.read(1)
            handle.seek(0)
            handle.write(bytes([value[0] ^ 1]))
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            verify_bank(bank_path)

    def test_load_bank_rejects_unsafe_part_and_source_paths(self) -> None:
        bank_path = build_bank(self.source, self.root / "bank-source-file")
        data = json.loads(bank_path.read_text())
        data["shards"][0]["file"] = "../outside.safetensors"
        bank_path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "basename"):
            load_bank(bank_path)

        bank_path = self._bank()
        data = json.loads(bank_path.read_text())
        data["shards"][0]["tensors"][0]["source_file"] = "../outside.safetensors"
        bank_path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Source shard escapes"):
            load_bank(bank_path)

    def test_load_bank_rejects_stacked_expert_inventory(self) -> None:
        bank_path = self._bank()
        data = json.loads(bank_path.read_text())
        entry = dict(data["shards"][0]["tensors"][0])
        entry["name"] = "model.layers.0.mlp.experts.gate_up_proj.weight"
        data["shards"][0]["tensors"].append(entry)
        bank_path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "stacked expert"):
            load_bank(bank_path)

    def test_build_bank_rejects_sliding_attention_schedule(self) -> None:
        config_path = self.root / "source" / "config.json"
        config = json.loads(config_path.read_text())
        config["layer_types"] = ["sliding_attention", "linear_attention"]
        config_path.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "full_attention and linear_attention"):
            build_bank(self.source, self.root / "sliding-bank")

    def test_run_sweep_revalidates_completed_artifact(self) -> None:
        bank_path = self._bank()
        output = self.root / "sweep"
        status_path = run_sweep(bank_path, output, variant_ids=["moe_router-fp4"], samples=0)
        first = json.loads(status_path.read_text())
        first_report = first["artifacts"]["moe_router-fp4"]["validation_report"]
        status_path = run_sweep(bank_path, output, variant_ids=["moe_router-fp4"], samples=0)
        second = json.loads(status_path.read_text())
        entry = second["artifacts"]["moe_router-fp4"]
        self.assertEqual(entry["status"], "static_passed")
        self.assertEqual(entry["resume_validation_count"], 1)
        self.assertNotEqual(entry["validation_report"], first_report)
        self.assertIn("validation-resume-1", entry["validation_report"])
        self.assertEqual(second["bank_verification"]["checked_shards"], len(load_bank(bank_path)["shards"]))

    def test_run_sweep_rejects_corrupt_bank_before_export(self) -> None:
        bank_path = self._bank()
        bank = load_bank(bank_path)
        shard = bank_path.parent / bank["shards"][0]["file"]
        with shard.open("r+b") as handle:
            handle.seek(0)
            value = handle.read(1)
            handle.seek(0)
            handle.write(bytes([value[0] ^ 1]))
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            run_sweep(bank_path, self.root / "sweep", variant_ids=["moe_router-fp4"])

    def test_resume_detects_corrupt_quantized_shard(self) -> None:
        bank_path = self._bank()
        output = self.root / "sweep"
        status_path = run_sweep(bank_path, output, variant_ids=["moe_router-fp4"], samples=0)
        status = json.loads(status_path.read_text())
        artifact = Path(status["artifacts"]["moe_router-fp4"]["artifact_manifest"])
        shard = next((artifact.parent / "weights").glob("fp4-*.safetensors"))
        with shard.open("r+b") as handle:
            handle.seek(-1, 2)
            value = handle.read(1)
            handle.seek(-1, 2)
            handle.write(bytes([value[0] ^ 1]))
        with self.assertRaisesRegex(ValueError, "Static validation failed on resume"):
            run_sweep(bank_path, output, variant_ids=["moe_router-fp4"], samples=0)
        failed = json.loads(status_path.read_text())["artifacts"]["moe_router-fp4"]
        self.assertEqual(failed["status"], "failed")
        self.assertIn("validation-resume-1", failed["validation_report"])


if __name__ == "__main__":
    unittest.main()
