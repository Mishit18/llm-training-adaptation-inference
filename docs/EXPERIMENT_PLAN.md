# Controlled implementation and experiment plan

## Evidence-first sequence

1. Run `python -m llm_systems.evidence` and `pytest -q`; do not alter the linked source-project results until these pass.
2. Build a dataset manifest with licence, checksum, split, duplicate/near-duplicate analysis, provenance and token accounting. Split before training and reject exact overlap with the held-out suite.
3. Run the bounded tokenizer study and select one tokenizer from its measured compression, throughput and sequence-length evidence.
4. Execute tiny CPU/GPU correctness fixtures before any expensive run: masking, shifted loss, RoPE, GQA mapping, SDPA parity, tied head, cache parity, checkpoint/resume and LoRA merge/unmerge.
5. Run the matched Mini-GPT baseline and four isolated ablations with a fixed seed, data split, context length, optimizer, token budget and schedule.
6. Conduct the controlled interruption/resume experiment alongside an uninterrupted control; save both traces and compare them with `resume_audit`.
7. Only then extend the existing Mistral work: Base, unquantized LoRA if hardware permits, QLoRA ranks/targets/data sizes, then target and general-regression evaluation.
8. Run serving measurements with model, precision, prompt/output lengths and concurrency recorded in a manifest. Human review remains a separate, genuinely blinded activity.

## Bounded budget

The existing 32M Mini-GPT and QLoRA artifacts are retained as historical evidence. New training must have a declared token and GPU-hour cap before it starts. The 60M scaling run, unquantized Mistral LoRA, DPO, full Mistral-serving benchmark and 50–100 human reviews are optional expensive work; none is represented as complete today.

## Current claim boundaries

There is no separately trained unquantized Mistral LoRA adapter and no human-reviewed preference result. The 210-prompt score is a deterministic template score; it must not be described as a human quality evaluation or factuality benchmark.
