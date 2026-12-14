"""Test-only synthetic fixtures for summarize_benchmark; no GPU or network work."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from experiments.chonk_quantization.benchmarking import summarize as MODULE


class SummaryTest(unittest.TestCase):
    def test_metrics_memory_and_missing_values(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            (checkpoint / "model.safetensors.index.json").write_text(
                json.dumps(
                    {"weight_map": {"a": "shard.safetensors", "b": "shard.safetensors"}}
                )
            )
            (checkpoint / "shard.safetensors").write_bytes(b"x" * 10)
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {"experiment_id": "exp", "model_checkpoint": str(checkpoint)}
                )
            )
            results = root / "results"
            results.mkdir()
            (results / "exp-rep-1.json").write_text(
                json.dumps({"output_throughput": 10.0, "duration": 2.0})
            )
            (results / "exp-rep-2.json").write_text(
                json.dumps(
                    {
                        "output_throughput": 30.0,
                        "duration": 4.0,
                        "median_ttft_ms": 1.0,
                        "p95_ttft_ms": 2.0,
                        "median_e2el_ms": 3.0,
                        "p95_e2el_ms": 4.0,
                    }
                )
            )
            (results / "gpu-memory-n0-0.log").write_text(
                "2026-01-01T00:00:00Z\n2026-01-01 00:00:00, 0, GPU, 10, 80, 1\n"
                "2026-01-01T00:00:01Z\n2026-01-01 00:00:01, 0, GPU, 20, 80, 2\n"
            )
            output = MODULE.summarize(manifest, results)
            self.assertEqual(output["aggregate"]["throughput_tokens_per_second"], 20.0)
            self.assertEqual(output["aggregate"]["runtime_seconds"], 3.0)
            self.assertIsNone(output["runs"][0]["ttft_p50_ms"])
            self.assertAlmostEqual(
                output["aggregate"]["peak_gpu_memory_gb"], 20 * 1024 * 1024 / 1e9
            )
            self.assertEqual(output["aggregate"]["peak_gpu_memory_scope"], "shared_run")
            self.assertEqual(output["model_storage"]["shard_bytes"], 10)
            self.assertGreater(output["model_storage"]["model_size_gb"], 10 / 1e9)

    def test_bad_scalar_fails_run_and_preserves_raw_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"experiment_id": "exp"}))
            results = root / "results"
            results.mkdir()
            raw = results / "exp-rep-1.json"
            raw.write_text(
                json.dumps({"output_throughput": float("nan")}, allow_nan=True)
            )
            before = raw.read_bytes()
            output = MODULE.summarize(manifest, results)
            self.assertEqual(output["runs"][0]["status"], "failed")
            self.assertEqual(raw.read_bytes(), before)
            self.assertEqual(output["aggregate"]["n_completed"], 0)


if __name__ == "__main__":
    unittest.main()
