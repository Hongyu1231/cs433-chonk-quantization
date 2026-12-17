"""Allocation overrides and unsupported-format guards, without cluster work."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.chonk_quantization import workflow
from experiments.chonk_quantization.native_eval import build_eval_config, required


class QuantizationSetupTest(unittest.TestCase):
    def test_comparable_integer_plans(self):
        workflow.validate_configs()

    def test_candidate_cannot_be_enabled_by_editing_status(self):
        for name in ("int8", "int4"):
            cfg = workflow.load_config(workflow.CONFIGS / f"{name}.yaml")
            cfg["status"] = "render_only"
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "unverified"):
                workflow.render(cfg, 1)

    def test_native_overrides_and_renders_without_submission(self):
        try:
            import evals.megatron_eval  # noqa: F401
        except ModuleNotFoundError as exc:
            if exc.name not in {"evals.megatron_eval", "spellbook"}:
                raise
            self.skipTest(f"lab Megatron launcher requires {exc.name}")
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            environment = {
                "SCRATCH": directory,
                "SLURM_ACCOUNT": "student_allocation",
                "SLURM_PARTITION": "normal",
                "SLURM_RESERVATION": "",
                "CHONK_EXPERIMENT_ID": "native-unit-test",
                "CHONK_NATIVE_ROOT": str(base / "native"),
                "CHONK_MEGATRON_ROOT": str(base / "megatron"),
                "CHONK_RESULTS_DIR": str(base / "results"),
                "CHONK_CACHE_ROOT": str(base / "cache"),
                "CHONK_NATIVE_EDF": str(base / "native.toml"),
                "WANDB_PROJECT": "",
            }
            with patch.dict(os.environ, environment), patch("subprocess.run") as process:
                native = build_eval_config(workflow.MODEL)
                self.assertEqual(native.account, "student_allocation")
                self.assertEqual(native.model_args_extra["load"], environment["CHONK_NATIVE_ROOT"])
                self.assertEqual(native.reservation, "")
                self.assertEqual(native.exclude, "")
                self.assertEqual(native.megatron_commit, "2861186bd504a523257e3a7339b69cd2cc70ff61")
                self.assertEqual(native.wandb_project, "")
                cfg = workflow.load_config(workflow.CONFIGS / "baseline.yaml")
                script = workflow.render(cfg, 123)
                self.assertIn("--account=student_allocation", script)
                self.assertNotIn("#SBATCH --reservation=SD-", script)
                self.assertNotIn("#SBATCH --account=infra01", script)
                process.assert_not_called()

    def test_control_does_not_silently_enable_fp8(self):
        cfg = workflow.load_config(workflow.CONFIGS / "hf_bf16_control.yaml")
        with (
            patch.dict(os.environ, {
                "FP8": "1", "SLURM_ACCOUNT": "student", "SLURM_PARTITION": "normal",
                "SCRATCH": "/scratch", "CHONK_RESULTS_DIR": "/results",
                "CHONK_EXPERIMENT_ID": "bf16-test",
            }),
            self.assertRaisesRegex(ValueError, "FP8=0"),
        ):
            workflow.render(cfg, None)

    def test_empty_or_placeholder_account_fails(self):
        for value in ("", "<SLURM_ACCOUNT>", "REPLACE_WITH_ACCOUNT"):
            with patch.dict(os.environ, {"SLURM_ACCOUNT": value}), self.assertRaises(ValueError):
                required("SLURM_ACCOUNT")


if __name__ == "__main__":
    unittest.main()
