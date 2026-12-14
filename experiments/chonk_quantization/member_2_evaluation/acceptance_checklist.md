# Likelihood acceptance for grouped Chonk

Run the local tests in the [runbook](README.md). They check these cases.

| Case | Expected behavior |
| --- | --- |
| Log probabilities `ln(0.5)`, `ln(0.25)` plus a masked context position | Two targets, total NLL `ln(8)`, mean loss `ln(8)/2`, PPL `sqrt(8)` |
| Unequal document lengths | Weight loss by the total scored-token count |
| Empty mask, zero total tokens, wrong prompt length or invalid logprob | Reject the likelihood output |
| Document shorter than, at, or longer than the prompt context limit | Score every position after the first once, with left context and no padding |
| Local endpoint fixture | Check tokenizer, token-ID requests, raw windows, reduction and completed artifact publication |
| Mixed or incomplete results | Reject mismatched corpus/target/runtime identities. Show missing rows only on explicit partial output |

The compute runner verifies the grouped artifact and records the actual serving
command and runtime versions. Before scoring the corpus, each served variant
must match the local tokenizer probe and return valid prompt logprobs for both
windows of a probe that exceeds the prompt context limit. Check
`acceptance.json`, `windows.jsonl.gz` and the server log inside the attempt
directory when investigating a failed probe. Only a completed grouped BF16
result unlocks the FP8/MXFP4 stage for that corpus and runtime.
