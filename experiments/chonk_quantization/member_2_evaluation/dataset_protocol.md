# Grouped Chonk quality protocol v1

## Corpus and reproducibility

The default benchmark uses all 60 articles in the WikiText-2 raw validation
split at Salesforce/wikitext commit `b08601e04326c79dfdd32d625aee71d232d685c3`.
The source parquet SHA256 is pinned in [quality_protocol.v1.yaml](quality_protocol.v1.yaml).
Pass that file to `quality_data` to build the frozen corpus. Each article
starts at a level-one heading. The article ID is the heading's zero-based source
row index prefixed with `validation:`. Join the original rows verbatim within
each article in source order. Preserve section headings and whitespace.
The freezer writes document count, corpus content hash and ordered ID hash
to `quality_config.json`. The runner verifies them before sending requests.
The default frozen corpus SHA256 is
`f40ef90382b7a55fca26d658d0133ee8c4c179dabdc396e8b834468856004f21`.
The pinned tokenizer produces 264,586 tokens in 60 independent articles.
After masking each article's first token, the expected scored total is 264,526
across 113 windows.

Select a smaller prefix with `--pilot-documents` for a separate pilot.
A Paloma subset can use the same implementation. Create a new protocol ID,
pin the chosen subset, split, shard revision and independently reviewed
source SHA256, set `layout: jsonl_gzip`, and specify a fixed document limit
or `null` for the entire shard. This layout selects nonempty `text` records
in shard order. State the chosen selection in the protocol and use a fresh
results root. The Paloma snapshot requires authenticated dataset access.
A WikiText score describes this English validation corpus under the stated
scoring rules. Reporting Paloma or a stock harness metric requires its own run.

## Tokenization and rolling windows

All models use the grouped handoff tokenizer identified by its exact
`tokenizer.json` SHA256. Encode with the tokenizer's built-in normalization
and `add_special_tokens=false`. Requests forward integer token IDs with
special-token insertion disabled. The runner compares server tokenization with
the pinned local tokenizer on a probe and checks the reported model and prompt
length on every request.

Each article is independent. Its first token has no left context and is
excluded. There is no inserted BOS, EOS, or padding. The server accepts 4096
tokens, with at most 4095 prompt tokens and one generated token. The generated
token has no part in scoring. The first prompt scores positions 1 through
4094 when available, with zero-based positions. Later prompts advance up to
2048 new targets while keeping up to 4095 input tokens including overlapping
left context. Only previously unscored positions enter the reduction.
A short final prompt may use extra earlier context within the 4095-token
limit. The probe sends a sequence longer than the prompt limit so an endpoint
must return aligned logprobs across both windows before corpus scoring begins.

## Loss, perplexity and sensitivity

For the actual token at each target position, read its natural log probability
from vLLM's `prompt_logprobs` map using the token ID. A missing actual token,
unexpected prompt length, invalid first-position logprob, or nonfinite scored
value fails the run. Every successful run retains request IDs, positions, raw
responses and per-window counts. The position range from `first_target` to
`end` reconstructs the target mask.

```text
sum_nll = sum(-ln P(actual token | preceding prompt tokens))
loss = sum_nll / scored_tokens
perplexity = exp(loss)
delta_nll = variant.loss - baseline.loss
delta_ppl = variant.perplexity - baseline.perplexity
```

Calculate total NLL and scored tokens across documents before dividing.
Positive delta NLL means higher loss on this corpus. The comparison checks
the source checkpoint, shared weight bank, runtime, frozen inputs, and a hash
over every scored token window and its context. WikiText and Paloma,
pilot and benchmark, and runs with different context or tokenizer policies
therefore require separate BF16 baselines.

The grouped artifacts use calibration-free RTN and the manifest must record
zero calibration tokens. Adapter-based runtime views restore low-precision
weights to BF16 for inference. Record that mode per result when interpreting
quality differences and use Member 3's separate measurements for performance.
