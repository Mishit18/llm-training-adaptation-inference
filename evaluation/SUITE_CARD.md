# Instruction Suite v1

This is a 210-case held-out instruction evaluation suite for comparing a base model, LoRA adapter, and QLoRA adapter under identical prompts and greedy decoding.

## Composition

| Task | Cases | Primary objective check |
|---|---:|---|
| Summarization | 35 | Required facts retained |
| Extraction | 30 | Required values and JSON keys |
| Classification | 25 | Exact label |
| Transformation | 25 | Exact output |
| JSON generation | 25 | Parseable JSON and required keys |
| Multi-constraint | 20 | Required list structure |
| Refusal | 15 | Refusal language, then human review |
| Context QA | 20 | Grounded answer |
| Long context | 15 | Exact retrieval |

## Protocol

1. Generate this suite only after the SFT training split is finalized.
2. Never add these cases or their generated variants to adaptation data.
3. Use the same prompt, `max_new_tokens`, greedy decoding, model version, and hardware notes for each compared system.
4. Run automatic scoring, then independently blind-review failures and a sample of passes.
5. Report automatic objective metrics separately from human-reviewed quality and hallucination findings.

## Limits

The suite is deliberately lightweight and not a replacement for a benchmark such as MMLU. Its purpose is direct measurement of instruction-following, structured output, and regression under the project’s own adaptation objective.
