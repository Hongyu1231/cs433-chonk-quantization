from __future__ import annotations

import gzip
import importlib.util
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.chonk_quantization.member_2_evaluation import quality_matrix
from experiments.chonk_quantization.member_2_evaluation.grouped import BASELINE, INDEX, VARIANTS
from experiments.chonk_quantization.member_2_evaluation.likelihood import (
    aggregate, nll_from_logprobs, rolling_windows, score_response,
)
from experiments.chonk_quantization.member_2_evaluation.quality_data import (
    freeze, load_frozen, sha256, wikitext_articles, write_json,
)
from experiments.chonk_quantization.member_2_evaluation.run_quality import run_quality
from experiments.chonk_quantization.member_2_evaluation.summarize_quality import collect, plot


def response_for(model, ids, logprob):
    return {
        "model": model, "usage": {"prompt_tokens": len(ids)},
        "choices": [{"prompt_logprobs": [None] + [
            {"0": {"logprob": math.log(0.4)}, str(token): {"logprob": logprob(pos)}}
            for pos, token in enumerate(ids[1:], 1)
        ]}],
    }


class LikelihoodTest(unittest.TestCase):
    def test_nll_mask_and_unequal_lengths(self):
        parts = [
            nll_from_logprobs([None, math.log(0.5), math.nan, math.log(0.25)], [False, True, False, True]),
            nll_from_logprobs([math.log(0.5)], [True]),
        ]
        self.assertAlmostEqual(parts[0][0], math.log(8))
        self.assertAlmostEqual(aggregate(parts)["loss"], math.log(16) / 3)
        self.assertAlmostEqual(aggregate(parts)["perplexity"], 16 ** (1 / 3))
        self.assertEqual(aggregate(parts)["scored_tokens"], 3)

    def test_invalid_scores_fail(self):
        for value in (math.nan, math.inf, -math.inf, None, True, 0.01):
            with self.subTest(value=value), self.assertRaises(ValueError):
                nll_from_logprobs([value], [True])
        for values, mask in (([0], []), ([0], [False]), ([], [])):
            with self.assertRaises(ValueError):
                nll_from_logprobs(values, mask)
        with self.assertRaises(ValueError):
            aggregate([])

    def test_rolling_windows_cover_each_target_once(self):
        for length in (0, 1, 2, 7, 8, 9, 11, 31, 4095, 4096, 7000):
            with self.subTest(length=length):
                windows = list(rolling_windows(length, 8, 3))
                self.assertEqual(
                    [i for _, target, end in windows for i in range(target, end)],
                    list(range(1, length)),
                )
                for start, target, end in windows:
                    self.assertLess(start, target)
                    self.assertLessEqual(end - start, 8)
        self.assertEqual(list(rolling_windows(10, 8, 3)), [(0, 1, 8), (2, 8, 10)])

    def test_extract_actual_ids_and_reject_shift_or_truncation(self):
        ids, mask = [11, 22, 33], [False, False, True]
        response = response_for("fixture", ids, lambda pos: math.log(0.25 if pos == 2 else 0.5))
        nll, count = score_response(response, "fixture", ids, mask)
        self.assertAlmostEqual(nll, math.log(4))
        self.assertEqual(count, 1)
        with self.assertRaisesRegex(ValueError, "prompt length"):
            score_response(response, "fixture", ids[:2], mask[:2])
        with self.assertRaisesRegex(ValueError, "cannot be scored"):
            score_response(response, "fixture", ids, [True, False, False])
        del response["choices"][0]["prompt_logprobs"][2]["33"]
        with self.assertRaisesRegex(ValueError, "Missing observed token ID"):
            score_response(response, "fixture", ids, mask)


class DataTest(unittest.TestCase):
    def test_wikitext_articles_keep_original_section_headings(self):
        rows = ["", " = First = \n", "", " = = Section = = \n", "body \n", " = Second = \n", "next\n"]
        self.assertEqual(wikitext_articles(rows), [
            {"id": "validation:1", "text": "".join(rows[1:5])},
            {"id": "validation:5", "text": "".join(rows[5:])},
        ])

    def test_freeze_rejects_mutations_and_preserves_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = freeze_fixture(root, "a" * 64)
            config, docs = load_frozen(config_path)
            self.assertEqual(config["scope"], "pilot")
            self.assertEqual([doc["id"] for doc in docs], ["fixture:0", "fixture:2"])
            corpus = config_path.parent / "documents.jsonl"
            corpus.write_bytes(corpus.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "content hash"):
                load_frozen(config_path)


def freeze_fixture(root, tokenizer_sha):
    source, protocol = root / "sample.jsonl.gz", root / "protocol.json"
    with gzip.open(source, "wt", encoding="utf-8") as stream:
        for text in ("Two short lines are sufficient.", " ", "A longer text tests how a rolling window keeps its context."):
            print(json.dumps({"text": text}), file=stream)
    write_json(protocol, {
        "schema_version": 1, "quality_config_id": "test-fixture", "scope": "pilot",
        "dataset": {"name": "fixture", "revision": "a" * 40, "split": "fixture", "subset": "fixture",
                    "shard": source.name, "source_sha256": sha256(source), "selection": "nonempty",
                    "layout": "jsonl_gzip", "document_limit": None},
        "tokenizer": {"revision": "fixture", "sha256": tokenizer_sha, "add_special_tokens": False},
        "tokenization": {"server_context_length": 8, "context_length": 7, "stride": 3, "padding": "none",
                         "normalization": "tokenizer_only", "target_mask": "each_document_token_after_first_once"},
        "calibration_isolation": {"method": "no_calibration"},
        "likelihood": {"backend": "vllm_prompt_logprobs", "unit": "natural_log_nll_per_token",
                       "reduction": "token_weighted_microaverage"},
    })
    return freeze(protocol, source, root / "frozen")


@unittest.skipUnless(importlib.util.find_spec("tokenizers"), "optional integration check requires tokenizers")
class RunnerTest(unittest.TestCase):
    def test_runner_with_public_tokenizer_fixture(self):
        from tokenizers import Tokenizer, models, pre_tokenizers

        vocab = {"[UNK]": 0, "Two": 1, "short": 2, "lines": 3, "a": 4, "text": 5}
        tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        self._check_runner(tokenizer)

    def test_runner_against_endpoint_fixture_with_real_chonk_tokenizer(self):
        from tokenizers import Tokenizer

        source_tokenizer = Path("conversions/chonk/reference/tokenizer.json")
        if not source_tokenizer.is_file():
            self.skipTest(f"requires lab tokenizer at {source_tokenizer}")
        self._check_runner(Tokenizer.from_file(str(source_tokenizer)))

    def _check_runner(self, tokenizer):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            weights = root / "weights"
            weights.mkdir()
            tokenizer.save(str(weights / "tokenizer.json"))
            write_json(weights / INDEX, {"weight_map": {}})
            write_json(weights / "config.json", {})
            manifest, profile = root / "artifact.json", root / "profile.json"
            token_hash = sha256(weights / "tokenizer.json")
            write_json(manifest, {
                "schema_version": 1, "artifact_kind": "hf",
                "artifact_id": "local-test-only", "variant_id": BASELINE, "group_id": None, "precision": "bf16",
                "checkpoint": {"path": str(weights), "index_sha256": sha256(weights / INDEX),
                               "config_sha256": sha256(weights / "config.json")},
                "source_checkpoint": {"revision": "fixture"}, "tokenizer": {"sha256": token_hash},
                "quantization": {"format": "bf16", "group_id": None, "changed_group_count": 0,
                                 "calibration": {"method": "none", "num_tokens": 0}},
                "weight_bank": {"manifest_sha256": "fixture"}, "loader_compatibility": {"status": "unverified"},
            })
            write_json(profile, {
                "artifact_id": "local-test-only", "variant_id": BASELINE, "backend": "vllm_prompt_logprobs",
                "server_context_length": 8, "model_dir": str(weights), "model": "fixture",
                "endpoint": "http://fixture", "runtime": {}, "server_runtime": {}, "loader_mode": "native",
            })
            config = freeze_fixture(root, token_hash)
            result_dir = root / BASELINE

            def post(url, payload):
                self.assertFalse(payload["add_special_tokens"])
                if url.endswith("/tokenize"):
                    return {"tokens": tokenizer.encode(payload["prompt"], add_special_tokens=False).ids}
                self.assertTrue(url.endswith("/v1/completions"))
                self.assertLessEqual(len(payload["prompt"]), 7)
                self.assertEqual(payload["prompt_logprobs"], 1)
                return response_for(payload["model"], payload["prompt"], lambda _: math.log(0.25))

            module = "experiments.chonk_quantization.member_2_evaluation.run_quality"
            models = json.dumps({"data": [{"id": "fixture", "root": str(weights)}]}).encode()
            with patch(f"{module}.urlopen", return_value=io.BytesIO(models)), patch(f"{module}._post", side_effect=post):
                result = json.loads(run_quality(manifest, profile, config, result_dir).read_text())
            _, docs = load_frozen(config)
            expected_count = sum(len(tokenizer.encode(doc["text"], add_special_tokens=False).ids) - 1 for doc in docs)
            self.assertEqual(result["scored_tokens"], expected_count)
            self.assertAlmostEqual(result["perplexity"], 4)
            with gzip.open(result_dir / "windows.jsonl.gz", "rt") as stream:
                records = [json.loads(line) for line in stream]
            self.assertEqual(sum(row["scored_tokens"] for row in records if not row["probe"]), expected_count)
            self.assertEqual(sum(row["probe"] for row in records), 2)
            self.assertEqual(json.loads((result_dir / "acceptance.json").read_text())["status"], "passed")
            baseline, rows, missing = collect(root, allow_partial=True)
            self.assertEqual(len(missing), 36)
            self.assertEqual(rows[0]["delta_nll"], 0)
            with self.assertRaisesRegex(ValueError, "Missing 36"):
                collect(root, allow_partial=False)
            variant = VARIANTS[1]
            variant_path = root / variant / "quality.json"
            variant_path.parent.mkdir()
            group, precision = variant.rsplit("-", 1)
            variant_result = {
                **result, "variant_id": variant, "group_id": group, "precision": precision,
                "quantization_format": "fp8_e4m3fn", "scoring_input_sha256": "different targets",
            }
            write_json(variant_path, variant_result)
            with self.assertRaisesRegex(ValueError, "scoring_input_sha256"):
                collect(root, allow_partial=True)
            variant_result["scoring_input_sha256"] = baseline["scoring_input_sha256"]
            write_json(variant_path, variant_result)
            _, rows, missing = collect(root, allow_partial=True)
            self.assertEqual(rows[1]["sensitivity_rank"], 1)
            self.assertEqual(rows[1]["delta_nll"], 0)
            self.assertEqual(len(missing), 35)
            if importlib.util.find_spec("matplotlib"):
                plot(root, rows, baseline, missing)
                self.assertTrue((root / "sensitivity.png").is_file())
                self.assertTrue((root / "sensitivity.svg").is_file())


class MatrixTest(unittest.TestCase):
    def test_canonical_matrix_and_baseline_gate(self):
        self.assertEqual((len(VARIANTS), len(set(VARIANTS)), VARIANTS[0]), (37, 37, BASELINE))
        self.assertEqual(sum(row.endswith("-fp8") for row in VARIANTS), 18)
        self.assertEqual(sum(row.endswith("-fp4") for row in VARIANTS), 18)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / "config.json"
            write_json(config, {"dataset": "example"})
            path = root / "baseline.json"
            source = {"revision": "example"}
            artifact = {"weight_bank": {"manifest_sha256": "bank"}, "source_checkpoint": source}
            runtime = {"vllm": "pinned"}
            valid = {
                "status": "completed", "variant_id": BASELINE, "evaluation_config_sha256": sha256(config),
                "weight_bank_sha256": "bank", "source_checkpoint": source, "runtime": runtime,
            }
            write_json(path, valid)
            self.assertEqual(quality_matrix.check_baseline(path, artifact, config, runtime), valid)
            with self.assertRaisesRegex(ValueError, "BF16 baseline"):
                quality_matrix.check_baseline(path, artifact, config, {"vllm": "different"})
