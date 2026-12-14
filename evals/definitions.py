"""Shared Apertus2 evaluation definitions."""

from __future__ import annotations

import dataclasses
from pathlib import Path

from evals.megatron_eval import MegatronEvalConfig

EVAL_DIR = Path(__file__).resolve().parent


@dataclasses.dataclass
class ApertusEvalConfig(MegatronEvalConfig):
    """Megatron evaluation config with an lm-eval few-shot override."""

    num_fewshot: int | None = dataclasses.field(
        default=None,
        metadata={"lm_eval_arg": True},
    )
    confirm_run_unsafe_code: bool = dataclasses.field(
        default=False,
        metadata={"lm_eval_arg": True},
    )


TOKENIZER = str(EVAL_DIR / "apertus-mul-200k-tokenizer")
CONTAINER_EDF = (
    "/capstor/store/cscs/swissai/infra01/users/gfu/img/alps-pytorch2512-a139.toml"
)
AGIEVAL_LSAT_AR_TASK = str(EVAL_DIR / "core_tasks" / "agieval_lsat_ar.yaml")
AGIEVAL_MATH_TASK = "agieval_math"

TASKS = [
    "piqa",
    "arc_challenge",
    "arc_easy",
    "hellaswag",
    "winogrande",
    "xcopa",
    "xnli",
    "xwinograd",
    "pawsx",
    "mmlu",
]
DATASET_PREFETCH = {
    "piqa": ["baber/piqa"],
    "arc_challenge": ["allenai/ai2_arc", "ARC-Challenge"],
    "arc_easy": ["allenai/ai2_arc", "ARC-Easy"],
    "hellaswag": ["Rowan/hellaswag"],
    "winogrande": ["allenai/winogrande", "winogrande_xl"],
    "mmlu": ["cais/mmlu", "all"],
    **{
        f"xcopa_{language}": ["xcopa", language]
        for language in (
            "et",
            "ht",
            "id",
            "it",
            "qu",
            "sw",
            "ta",
            "th",
            "tr",
            "vi",
            "zh",
        )
    },
    **{
        f"xnli_{language}": ["xnli", language]
        for language in (
            "ar",
            "bg",
            "de",
            "el",
            "en",
            "es",
            "fr",
            "hi",
            "ru",
            "sw",
            "th",
            "tr",
            "ur",
            "vi",
            "zh",
        )
    },
    **{
        f"xwinograd_{language}": ["Muennighoff/xwinograd", language]
        for language in ("en", "fr", "jp", "pt", "ru", "zh")
    },
    **{
        f"paws_{language}": ["paws-x", language]
        for language in ("en", "de", "es", "fr", "ja", "ko", "zh")
    },
}

CORE_DATASET_PREFETCH = {
    AGIEVAL_LSAT_AR_TASK: ["hails/agieval-lsat-ar"],
    AGIEVAL_MATH_TASK: ["hails/agieval-math"],
    "arc_challenge": ["allenai/ai2_arc", "ARC-Challenge"],
    "arc_easy": ["allenai/ai2_arc", "ARC-Easy"],
    "boolq": ["aps/super_glue", "boolq"],
    "commonsense_qa": ["tau/commonsense_qa"],
    "copa": ["aps/super_glue", "copa"],
    "hellaswag": ["Rowan/hellaswag"],
    "lambada_openai": ["EleutherAI/lambada_openai", "default"],
    "mmlu": ["cais/mmlu", "all"],
    "openbookqa": ["allenai/openbookqa", "main"],
    "piqa": ["baber/piqa"],
    "winogrande": ["allenai/winogrande", "winogrande_xl"],
}


ENGLISH_CORE_EVALS = (
    (
        10,
        [
            "arc_easy",
            "arc_challenge",
            "boolq",
            "commonsense_qa",
            "hellaswag",
            "piqa",
        ],
    ),
    (5, ["mmlu"]),
    (
        0,
        [
            "copa",
            "hellaswag",
            "lambada_openai",
            "mmlu",
            "openbookqa",
            "winogrande",
            "arc_easy",
            "arc_challenge",
            "boolq",
            "commonsense_qa",
            "piqa",
        ],
    ),
)
GLOBAL_MMLU_LANGUAGES = (
    "ar",
    "bn",
    "de",
    "en",
    "es",
    "fr",
    "hi",
    "id",
    "it",
    "ja",
    "ko",
    "pt",
    "sw",
    "yo",
    "zh",
)
GLOBAL_MMLU_TASKS = [f"global_mmlu_{language}" for language in GLOBAL_MMLU_LANGUAGES]
MULTILINGUAL_CORE_EVALS = (
    (
        0,
        [
            "xcopa",
            "xnli",
            "xwinograd",
            "pawsx",
            "arc_multilingual",
            "hellaswag_multilingual",
            "include_base_44",
            *GLOBAL_MMLU_TASKS,
        ],
    ),
)
NIAH_GROUPS = {
    "niah-4k": 4096,
    "niah-8k": 8192,
    "niah-16k": 16384,
}
PALOMA_DATASET_NAMES = (
    "4chan_meta_sep",
    "c4_100_domains",
    "c4_en",
    "dolma-v1_5",
    "dolma_100_programing_languages",
    "dolma_100_subreddits",
    "falcon-refinedweb",
    "gab",
    "m2d2_s2orc_unsplit",
    "m2d2_wikipedia_unsplit",
    "manosphere_meta_sep",
    "mc4",
    "ptb",
    "redpajama",
    "twitterAAE_HELM_fixed",
    "wikitext_103",
)
PALOMA_EVALS = ((None, ["paloma"]),)
CODING_EVALS = ((None, ["humaneval", "mbpp"]),)
MATH_EVALS = ((5, ["gsm8k"]),)
CODING_MATH_EVALS = ((None, ["humaneval", "mbpp", "gsm8k"]),)

MULTILINGUAL_DATASET_PREFETCH = {
    task: dataset
    for task, dataset in DATASET_PREFETCH.items()
    if task.startswith(("xcopa_", "xnli_", "xwinograd_", "paws_"))
} | {
    f"global_mmlu_{language}": ["CohereForAI/Global-MMLU-Lite", language]
    for language in GLOBAL_MMLU_LANGUAGES
}
PALOMA_DATASET_PREFETCH = {
    f"paloma_{dataset_name}": ["allenai/paloma", dataset_name]
    for dataset_name in PALOMA_DATASET_NAMES
}
CODING_DATASET_PREFETCH = {
    "humaneval": ["openai/openai_humaneval"],
    "mbpp": ["google-research-datasets/mbpp", "full"],
}
MATH_DATASET_PREFETCH = {"gsm8k": ["openai/gsm8k", "main"]}
CODING_MATH_DATASET_PREFETCH = CODING_DATASET_PREFETCH | MATH_DATASET_PREFETCH

EVAL_GROUPS = {
    "classical": ((None, TASKS),),  # The task definitions supply zero-shot defaults.
    "core-tasks": ENGLISH_CORE_EVALS,  # Backward-compatible English alias.
    "english": ENGLISH_CORE_EVALS,
    "multilingual": MULTILINGUAL_CORE_EVALS,
    "paloma": PALOMA_EVALS,
    "coding": CODING_EVALS,
    "math": MATH_EVALS,
    "coding-math": CODING_MATH_EVALS,
}
EVAL_GROUP_PREFETCH = {
    "classical": DATASET_PREFETCH,
    "core-tasks": CORE_DATASET_PREFETCH,
    "english": CORE_DATASET_PREFETCH,
    "multilingual": MULTILINGUAL_DATASET_PREFETCH,
    "paloma": PALOMA_DATASET_PREFETCH,
    "coding": CODING_DATASET_PREFETCH,
    "math": MATH_DATASET_PREFETCH,
    "coding-math": CODING_MATH_DATASET_PREFETCH,
}
EVAL_GROUP_NAMES = tuple(EVAL_GROUPS)
