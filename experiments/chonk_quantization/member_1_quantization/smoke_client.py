"""Load/generation smoke client for one vLLM server (stdlib only; runs in the container).

Waits for ``/health``, then for a few fixed texts: greedy completion (64 tokens) and
prompt log-likelihood via ``prompt_logprobs``. The token ids come from ``/tokenize``
so each prompt token's own log-probability is read exactly. This is a loading and
sanity check, NOT Member 2's quality protocol: the texts are short and hand-written.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.request
from pathlib import Path

TEXTS = {
    "english": "The committee met on Tuesday to review the budget. After a long discussion, "
    "they agreed to postpone the decision until more information about the costs was available.",
    "german": "Die Bahn hatte wegen eines Stellwerksausfalls fast eine Stunde Verspaetung, "
    "deshalb kamen die meisten Teilnehmer erst nach dem Mittagessen in Lausanne an.",
    "code": "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n"
    "    return a\n\nprint([fibonacci(i) for i in range(10)])\n",
    "math": "To solve 3x + 7 = 22, subtract 7 from both sides to get 3x = 15, "
    "then divide both sides by 3, which gives x = 5.",
    "factual": "Water boils at 100 degrees Celsius at sea level. At higher altitudes the air "
    "pressure is lower, so water boils at a lower temperature.",
}
PROMPTS = [
    "The capital of Switzerland is",
    "Quantization reduces the memory footprint of a neural network by",
    "def is_prime(n):\n",
    "Translate to French: 'Good morning, how are you?'\nFrench:",
]


def _post(url: str, payload: dict, timeout: float = 600) -> dict:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _wait(url: str, server_pid: int, deadline_s: float) -> float:
    start = time.time()
    while time.time() - start < deadline_s:
        if not Path(f"/proc/{server_pid}").exists():
            raise RuntimeError("vLLM server exited before becoming healthy")
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=5) as response:
                if response.status == 200:
                    return time.time() - start
        except OSError:
            pass
        time.sleep(10)
    raise TimeoutError("vLLM server did not become healthy in time")


def _prompt_nll(url: str, model: str, text: str) -> dict:
    ids = _post(f"{url}/tokenize", {"model": model, "prompt": text})["tokens"]
    result = _post(
        f"{url}/v1/completions",
        {"model": model, "prompt": text, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 1},
    )
    entries = result["choices"][0]["prompt_logprobs"]
    if len(entries) != len(ids):
        raise ValueError(f"{len(entries)} prompt logprobs for {len(ids)} tokens")
    logprobs = [entry[str(token)]["logprob"] for token, entry in zip(ids[1:], entries[1:], strict=True)]
    nll = -sum(logprobs)
    return {"tokens": len(logprobs), "sum_nll": nll, "mean_nll": nll / len(logprobs),
            "ppl": math.exp(nll / len(logprobs)), "token_ids": ids}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="chonk")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server-pid", type=int, required=True)
    parser.add_argument("--deadline-s", type=float, default=2400)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report: dict = {"variant": os.environ.get("VARIANT"), "model_dir": os.environ.get("MODEL_DIR")}
    report["seconds_to_healthy"] = _wait(args.url, args.server_pid, args.deadline_s)
    report["models"] = json.loads(urllib.request.urlopen(f"{args.url}/v1/models").read())
    generations = []
    for prompt in PROMPTS:
        started = time.time()
        result = _post(f"{args.url}/v1/completions",
                       {"model": args.model, "prompt": prompt, "max_tokens": 64, "temperature": 0})
        choice = result["choices"][0]
        generations.append({"prompt": prompt, "text": choice["text"], "finish_reason": choice["finish_reason"],
                            "completion_tokens": result["usage"]["completion_tokens"],
                            "seconds": time.time() - started})
    report["generations"] = generations
    report["likelihood"] = {name: _prompt_nll(args.url, args.model, text) for name, text in TEXTS.items()}
    (args.out / "smoke.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "models"}, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
