"""Safe Member 3 loading adapter scaffold.

This module deliberately performs no file writes, model loading, network calls,
GPU work, or SLURM operations. The implementation should eventually render the
existing Chonk server path after the artifact and loader contracts pass review.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def render_model_server(
    artifact_manifest: Path, loader_profile: Path, output_dir: Path
) -> Path:
    """Return a reviewable upstream server script/config without executing it.

    TODO Member 3:
      * Validate versioned manifest/profile identities, paths, hashes, and
        capability declarations.
      * Map only verified dtype, quantization, kernel, and module options to
        the existing Chonk vLLM/Spellbook renderer.
      * Save profile/config hashes and reject output overwrites.
      * Preserve the shared runtime-help, CUDA, health, cleanup, and safety
        gates in ``../benchmarking/orchestrate.py``.

    Never infer integer support from a format label or enable it by changing a
    candidate status alone. Current orchestration remains HF BF16 only.
    """
    del artifact_manifest, loader_profile, output_dir
    raise NotImplementedError(
        "Member 3 loading scaffold is not implemented. Validate the artifact "
        "and loader profile, then connect this function to the existing "
        "benchmarking/orchestrate.py server renderer; no model was loaded and "
        "no output was written."
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Member 3 loading scaffold; safe until the shared adapter is implemented."
    )
    parser.add_argument("--artifact-manifest", type=Path, required=True)
    parser.add_argument("--loader-profile", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        render_model_server(
            args.artifact_manifest,
            args.loader_profile,
            args.output_dir,
        )
    except NotImplementedError as error:
        parser.exit(2, f"Incomplete loading template: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
