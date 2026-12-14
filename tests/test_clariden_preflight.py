"""No-cluster tests for the Clariden preflight report."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.clariden import preflight


class ClaridenPreflightTest(unittest.TestCase):
    def test_hf_index_sizes_shards_and_allowlisted_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(
                json.dumps({"model_type": "apertus2", "hidden_size": 8, "secret": "omit"}),
                encoding="utf-8",
            )
            (root / "a.safetensors").write_bytes(b"a" * 3)
            (root / "b.safetensors").write_bytes(b"b" * 5)
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"x": "a.safetensors", "y": "b.safetensors"}}),
                encoding="utf-8",
            )
            report = preflight.inspect_hf_checkpoint(root)
            self.assertEqual(report["index"]["logical_weight_bytes"], 8)
            self.assertTrue(report["index"]["all_shards_present"])
            self.assertEqual(report["config"]["metadata"], {"model_type": "apertus2", "hidden_size": 8})
            self.assertNotIn("secret", json.dumps(report))
            self.assertEqual(report["issues"], [])

    def test_hf_index_rejects_path_traversal_and_missing_shard(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "hf"
            root.mkdir()
            (root / "config.json").write_text("{}", encoding="utf-8")
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"bad": "../outside.safetensors", "missing": "missing.safetensors"}}),
                encoding="utf-8",
            )
            report = preflight.inspect_hf_checkpoint(root)
            self.assertFalse(report["index"]["all_shards_present"])
            self.assertIn("index_shard_outside_checkpoint", report["issues"])
            self.assertIn("index_shard_missing", report["issues"])

    def test_malformed_config_is_reported_without_crashing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text("[]", encoding="utf-8")
            report = preflight.inspect_hf_checkpoint(root)
            self.assertIn("config_json_invalid", report["issues"])
            self.assertIn("safetensors_index_missing", report["issues"])

    def test_native_root_is_shallow(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "iter_0000001").mkdir()
            (root / "nested").mkdir()
            (root / "nested" / "iter_0000002").mkdir()
            (root / "latest_checkpointed_iteration.txt").write_text("1\n", encoding="utf-8")
            report = preflight.inspect_native_root(root)
            self.assertEqual(report["direct_iterations"], ["iter_0000001"])
            self.assertEqual(report["latest_tracker"]["value"], "1")

    def test_command_timeout_and_job_launch_guard(self) -> None:
        with patch(
            "scripts.clariden.preflight.subprocess.run",
            side_effect=__import__("subprocess").TimeoutExpired(["sinfo"], 30),
        ):
            report = preflight.run_command(("sinfo",))
        self.assertTrue(report["timed_out"])
        with self.assertRaisesRegex(ValueError, "job-launching"):
            preflight.run_command(("sbatch", "job.sh"))

    def test_output_is_exclusive_and_identity_report_does_not_dump_environment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            command = {
                "argv": [], "available": True, "returncode": 0,
                "stdout": "value", "stderr": "", "timed_out": False,
                "duration_seconds": 0.0,
            }
            with patch("scripts.clariden.preflight.run_command", return_value=command), patch.dict(
                "os.environ", {"HOME": directory, "SCRATCH": directory, "SECRET_TOKEN": "omit"}, clear=False
            ):
                self.assertEqual(preflight.main(["--output", str(output)]), 0)
                self.assertEqual(preflight.main(["--output", str(output)]), 2)
            payload = output.read_text(encoding="utf-8")
            self.assertNotIn("SECRET_TOKEN", payload)
            self.assertNotIn("omit", payload)
            json.loads(payload)


if __name__ == "__main__":
    unittest.main()
