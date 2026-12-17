"""Tests for benchmark planning and execution guards; no GPU or network work."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.chonk_quantization.benchmarking import orchestrate
from experiments.chonk_quantization.benchmarking.orchestrate import (
    OrchestrationError,
    RenderInputs,
    render_artifacts,
    run_manifest,
)
from experiments.chonk_quantization.benchmarking.plan import (
    BenchmarkPlanError,
    BenchmarkSpec,
    build_plan,
    execute_plan,
    main,
    validate_runtime_help,
)

HELP = """--backend --base-url --endpoint --model --tokenizer --dataset-name
--random-input-len --random-output-len --num-prompts --request-rate
--max-concurrency --num-warmups --seed --save-result --result-dir
--result-filename --percentile-metrics --metric-percentiles
--trust-remote-code --metadata --ignore-eos --random-range-ratio"""


def spec(directory: str) -> BenchmarkSpec:
    return BenchmarkSpec(
        experiment_id="bf16-control-test",
        model="chonk",
        tokenizer="/models/chonk",
        server_url="http://127.0.0.1:8000",
        checkpoint="/models/chonk",
        output_dir=directory,
        quantization_format="bf16",
        target_modules="mlp_routed_shared_dense",
        config_sha256="a" * 64,
    )


def render_inputs(root: Path, config: Path | None = None) -> RenderInputs:
    model = root / "model"
    model.mkdir(parents=True)
    tokenizer = model / "tokenizer.json"
    tokenizer.write_text("{}", encoding="utf-8")
    edf = root / "image.toml"
    edf.write_text("[container]\n", encoding="utf-8")
    scratch = root / "scratch"
    scratch.mkdir()
    return RenderInputs(
        experiment_id="hf-bf16-control-test",
        model=model,
        checkpoint=model,
        tokenizer=tokenizer,
        container_edf=edf,
        repo_root=Path.cwd().resolve(),
        scratch_root=scratch,
        output_dir=root / "rendered",
        results_dir=root / "results",
        config=(config or Path("experiments/chonk_quantization/configs/hf_bf16_control.yaml")).resolve(),
        account="infra01",
        partition="normal",
        host_python="/users/example/.venv/bin/python3.13",
    )


class BenchmarkPlanTest(unittest.TestCase):
    def test_plan_has_three_reproducible_commands_and_no_values(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            plan = build_plan(spec(directory), HELP)
        self.assertEqual(plan["repetitions"], 3)
        self.assertEqual(len(plan["benchmark_command"]), 3)
        self.assertEqual(plan["measurement_status"], "unmeasured")
        self.assertEqual(plan["benchmark_command"][0][0:4], ["vllm", "bench", "serve", "--backend"])
        self.assertIn("--num-warmups", plan["benchmark_command"][0])
        self.assertIn("--save-result", plan["benchmark_command"][0])
        self.assertIn("--ignore-eos", plan["benchmark_command"][0])
        self.assertIn("--random-range-ratio", plan["benchmark_command"][0])
        self.assertIn("--metadata", plan["benchmark_command"][0])
        self.assertEqual(plan["config_sha256"], "a" * 64)
        self.assertNotIn("throughput_tokens_per_second", plan)

    def test_runtime_help_gate_rejects_unknown_or_old_cli(self) -> None:
        with self.assertRaisesRegex(BenchmarkPlanError, "--num-warmups"):
            validate_runtime_help(HELP.replace("--num-warmups", ""))

    def test_runtime_help_gate_does_not_accept_flag_prefix(self) -> None:
        with self.assertRaisesRegex(BenchmarkPlanError, "--seed"):
            validate_runtime_help(HELP.replace("--seed", "--seed-other"))

    def test_execution_requires_two_independent_gates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            plan = build_plan(spec(directory), HELP)
            with self.assertRaisesRegex(PermissionError, "--execute"):
                execute_plan(plan, environment={"CS433_BENCHMARK_APPROVED": "1", "SLURM_JOB_ID": "1"})
            with self.assertRaisesRegex(PermissionError, "CS433_BENCHMARK_APPROVED"):
                execute_plan(plan, execute=True, environment={"SLURM_JOB_ID": "1"})
            with self.assertRaisesRegex(PermissionError, "SLURM_JOB_ID"):
                execute_plan(plan, execute=True, environment={"CS433_BENCHMARK_APPROVED": "1"})

    def test_cli_run_without_execute_writes_no_plan_or_result(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            help_path = Path(directory) / "help.txt"
            help_path.write_text(HELP, encoding="utf-8")
            plan_path = Path(directory) / "plan.json"
            with self.assertRaises(SystemExit):
                main(
                    [
                        "run",
                        "--tokenizer",
                        "/models/chonk",
                        "--checkpoint",
                        "/models/chonk",
                        "--server-url",
                        "http://127.0.0.1:8000",
                        "--output-dir",
                        str(Path(directory) / "results"),
                        "--runtime-help",
                        str(help_path),
                        "--plan-output",
                        str(plan_path),
                    ]
                )
            # Refusal happens before any plan or benchmark artifact is created.
            self.assertFalse((Path(directory) / "results").exists())
            self.assertFalse(plan_path.exists())

    def test_success_requires_nonempty_result_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            plan = build_plan(spec(directory), HELP)
            plan["output_dir"] = directory

            def fake_run(command, **kwargs):
                result_path = Path(command[command.index("--result-dir") + 1]) / command[
                    command.index("--result-filename") + 1
                ]
                result_path.parent.mkdir(parents=True, exist_ok=True)
                result_path.write_text("{}", encoding="utf-8")
                return type("Completed", (), {"returncode": 0, "stdout": "ok"})()

            with patch(
                "experiments.chonk_quantization.benchmarking.plan.subprocess.run",
                side_effect=fake_run,
            ), self.assertRaisesRegex(BenchmarkPlanError, "empty"):
                execute_plan(
                    plan,
                    execute=True,
                    environment={"CS433_BENCHMARK_APPROVED": "1", "SLURM_JOB_ID": "123"},
                )

    def test_no_shell_interpolation_in_rendered_command(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            dangerous = spec(directory)
            object.__setattr__(dangerous, "server_url", "http://127.0.0.1:8000")
            plan = build_plan(dangerous, HELP)
            for argument in plan["benchmark_command"][0]:
                self.assertNotIn("$", argument)
                self.assertNotIn("`", argument)


def render_wrapper(inputs: RenderInputs) -> dict[str, Path]:
    # Exercise our manifest, wrapper and execution guards without the lab launcher.
    with patch.object(orchestrate, "_render_server", return_value="#!/bin/sh\nexit 1\n"):
        return render_artifacts(inputs)


class BenchmarkOrchestrationTest(unittest.TestCase):
    def test_probe_uses_reserved_node_memory_for_large_image_startup(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifacts = render_wrapper(render_inputs(Path(directory)))
            manifest = json.loads(artifacts["manifest"].read_text())
            def captured_probe(command, **kwargs):
                Path(manifest["runtime_help_path"]).write_text(HELP)
                Path(manifest["server_help_path"]).write_text("--no-enable-prefix-caching")
                return type("Completed", (), {"returncode": 0, "stdout": "test-only probe"})()
            with patch.object(orchestrate.subprocess, "run", side_effect=captured_probe) as run:
                orchestrate._probe_runtime(manifest, orchestrate._container_environment(manifest))
            command = run.call_args.args[0]
            self.assertIn("--mem=800G", command)
            self.assertIn("--nodes=1", command)
            self.assertNotIn("--mem=4G", command)

    def test_failed_runtime_probe_never_starts_server(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifacts = render_wrapper(render_inputs(Path(directory)))
            with (
                patch.dict("os.environ", {"CS433_BENCHMARK_APPROVED": "1", "SLURM_JOB_ID": "test-only"}),
                patch.object(orchestrate, "_probe_runtime", side_effect=OrchestrationError("unsupported CLI")),
                patch.object(orchestrate.subprocess, "Popen") as start,
                self.assertRaisesRegex(OrchestrationError, "unsupported CLI"),
            ):
                run_manifest(artifacts["manifest"], execute=True)
            start.assert_not_called()
            status = json.loads((Path(directory) / "results/benchmark-status.json").read_text())
            self.assertEqual(status["status"], "failed")

    def test_existing_status_is_preserved_before_any_probe(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifacts = render_wrapper(render_inputs(Path(directory)))
            status = Path(directory) / "results/benchmark-status.json"
            previous = '{"status":"completed","keep":"previous result"}'
            status.write_text(previous)
            with (
                patch.dict("os.environ", {"CS433_BENCHMARK_APPROVED": "1", "SLURM_JOB_ID": "test-only"}),
                patch.object(orchestrate, "_probe_runtime") as probe,
                self.assertRaises(FileExistsError),
            ):
                run_manifest(artifacts["manifest"], execute=True)
            probe.assert_not_called()
            self.assertEqual(status.read_text(), previous)

    def test_lab_server_render(self) -> None:
        try:
            import tools.inference.vllm_server  # noqa: F401
        except ModuleNotFoundError as exc:
            if exc.name not in {"tools", "tools.inference", "tools.inference.vllm_server", "spellbook"}:
                raise
            self.skipTest(f"lab vLLM launcher requires {exc.name}")
        with tempfile.TemporaryDirectory() as directory:
            artifacts = render_artifacts(render_inputs(Path(directory)))
            server = artifacts["server"].read_text(encoding="utf-8")
        self.assertIn("#SBATCH --nodes=4", server)
        self.assertIn("#SBATCH --gpus-per-node=4", server)
        self.assertIn("--no-enable-prefix-caching", server)

    def test_render_emits_reviewable_four_node_wrapper_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifacts = render_wrapper(render_inputs(Path(directory)))
            wrapper = artifacts["wrapper"].read_text(encoding="utf-8")
            manifest = json.loads(artifacts["manifest"].read_text(encoding="utf-8"))

        self.assertIn("#SBATCH --nodes=4", wrapper)
        self.assertIn("#SBATCH --gpus-per-node=4", wrapper)
        self.assertIn("#SBATCH --cpus-per-task=288", wrapper)
        self.assertIn("#SBATCH --time=01:00:00", wrapper)
        self.assertIn("--execute", wrapper)
        self.assertIn("CS433_BENCHMARK_APPROVED", wrapper)
        self.assertIn("SLURM_JOB_ID", wrapper)
        self.assertNotIn("\nsbatch ", wrapper)
        self.assertEqual(manifest["comparison_family"], "hf_weight_only")
        self.assertEqual(manifest["quantization_format"], "bf16")
        self.assertEqual(manifest["training_token_count_status"], "unverified")
        self.assertEqual(manifest["prefix_cache_flag"], "--no-enable-prefix-caching")
        self.assertEqual(manifest["server_seed"], 1234)
        self.assertEqual(manifest["repetitions"], 3)

    def test_render_rejects_non_control_quantization_config(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            control = Path("experiments/chonk_quantization/configs/hf_bf16_control.yaml").read_text(
                encoding="utf-8"
            )
            bad_config = root / "bad.yaml"
            bad_config.write_text(control.replace("quantization_format: bf16", "quantization_format: int8"), encoding="utf-8")
            with self.assertRaisesRegex(OrchestrationError, "HF BF16 control"):
                render_artifacts(render_inputs(root, bad_config))
            self.assertFalse((root / "rendered").exists())

    def test_run_requires_execution_gate_before_reading_or_starting_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifacts = render_wrapper(render_inputs(Path(directory)))
            with self.assertRaisesRegex(PermissionError, "--execute"):
                run_manifest(artifacts["manifest"], execute=False)
            self.assertFalse((Path(directory) / "results" / "benchmark-status.json").exists())


if __name__ == "__main__":
    unittest.main()
