# LLM Architecture Efficient Fine Tuning and Inference

This repository is the integration layer for two linked experiments:

1. `../mini-gpt`: a 32.31M decoder-only Transformer trained from scratch.
2. `../mistral-7b-qlora-lora-finetuning`: Mistral-7B adapter fine-tuning with LoRA and NF4 QLoRA.

Together they form one evidence-backed LLM systems story:

```text
data validation -> train a decoder from first principles -> evaluate and benchmark
-> implement LoRA -> adapt Mistral-7B with QLoRA -> evaluate instruction quality
-> serve adapters through one documented interface
```

This repository intentionally does not copy model checkpoints, datasets, or the source implementations. Each remains independently reproducible; this layer adds shared contracts, cross-project evidence checks, an instruction-evaluation format, and an API contract.

## What is verified today

| Stage | Existing evidence | Owner repository |
|---|---|---|
| Pretraining | 32.31M modern decoder, TinyStories held-out PPL 9.82 | `mini-gpt` |
| Architecture comparison | Five-epoch modern PPL 14.25 vs baseline 19.49 | `mini-gpt` |
| Inference | KV-cache batch-8 throughput 1,014 vs 446 tok/s | `mini-gpt` |
| Adaptation | Mistral-7B NF4 QLoRA, rank 8, 6.82M trainable parameters | `mistral-7b-qlora-lora-finetuning` |
| Adaptation validation | Held-out PPL 4.9675 -> 2.6190 on the recorded setup | `mistral-7b-qlora-lora-finetuning` |

All figures above are linked evidence, not a newly rerun combined experiment. Run `python -m llm_systems.evidence` before reporting them; it validates the expected artifacts and flags inconsistent token accounting.

## Quick start

```powershell
cd D:\GITHUB\ML PROJECTS\llm-training-adaptation-inference
python -m pip install -e .[dev]
python -m llm_systems.evidence
pytest -q
uvicorn llm_systems.api:app --reload
```

## Current implementation plan

1. Version and validate the training/adaptation datasets before processing.
2. Run the shared held-out instruction suite for base Mistral and the QLoRA adapter. `evaluation/instruction_suite_v1.jsonl` contains 210 versioned cases; its protocol is documented in `evaluation/SUITE_CARD.md`.
3. Add a checkpoint-resume equivalence test for Mini-GPT.
4. Report base vs LoRA vs QLoRA quality-memory-latency trade-offs under identical prompts.
5. Run expanded concurrency and failure-recovery benchmarks before making any production-capacity claim.

The full controlled order, experiment budget boundary and claim limitations are in [EXPERIMENT_PLAN.md](docs/EXPERIMENT_PLAN.md). Each new run must write a manifest containing the commit, dataset and tokenizer versions/checksums, seed, environment, hardware, precision, tokens, timing, memory, checkpoint and results. The contract lives in `configs/experiment_contract.json` and `llm_systems.run_manifest`.

## Reproducibility boundary

The integration layer is independently versioned and testable. Real model inference uses explicit read-only mounts for local sibling source repositories and checkpoints because weights and datasets are not redistributed; use [docker-compose.local-models.yml](docker-compose.local-models.yml) for the real-backend container profile. See [DEPENDENCIES.md](docs/DEPENDENCIES.md), [DATA_LICENSES.md](reports/DATA_LICENSES.md), and [SAFETY_LIMITATIONS.md](docs/SAFETY_LIMITATIONS.md).

## Data lineage before adaptation

Before any new fine-tuning run, record a dataset fingerprint, exact duplicate count, text-length distribution, and exact overlap against the held-out evaluation suite. This intentionally fails closed at the reporting layer: a non-zero overlap means the suite cannot support an unbiased instruction-quality claim.

```powershell
python -m llm_systems.data_lineage --dataset path\\to\\training.jsonl --text-fields instruction input output --suite evaluation/instruction_suite_v1.jsonl --output reports/training_data_lineage.json
```

## Guardrails

- Do not compare perplexities across different tokenizers, corpora, or label handling.
- Do not claim the QLoRA run improves reasoning from the mixed ARC-Easy diagnostic.
- The best TinyStories checkpoint used `16,296,272` staged training tokens: `15,277,755` before continuation plus `1,018,517` low-LR continuation tokens.
- Do not call the API production-ready until request limits, backend integration, telemetry, and concurrency tests are complete.

## Resume framing

> Built an LLM training, adaptation and inference system: trained and ablated a 32.31M decoder-only Transformer with modern attention components, then adapted Mistral-7B via NF4 QLoRA on an 8GB GPU; evaluated quality, memory and latency using shared reproducible evidence contracts.

Use the individual measured bullets only where the supporting report and evaluation protocol are named.

## Run the instruction suite

The suite uses deterministic greedy decoding so base and adapter comparisons use identical decoding. First generate outputs, then score them. The automatic score is deliberately conservative; hallucination and nuanced task quality require human review.

```powershell
$q = "..\\mistral-7b-qlora-lora-finetuning"
python -m llm_systems.run_instruction_eval --suite evaluation/instruction_suite_v1.jsonl --qlora-root $q --config "$q/configs/t4_mistral_alpaca_qlora.json" --output reports/base_instruction_outputs.jsonl
python -m llm_systems.run_instruction_eval --suite evaluation/instruction_suite_v1.jsonl --qlora-root $q --config "$q/configs/t4_mistral_alpaca_qlora.json" --adapter-dir "$q/outputs/mistral7b-alpaca-cleaned-qlora-r8" --output reports/qlora_instruction_outputs.jsonl
python -m llm_systems.score_instruction_eval --suite evaluation/instruction_suite_v1.jsonl --generations reports/base_instruction_outputs.jsonl --output reports/base_instruction_scores.json
python -m llm_systems.score_instruction_eval --suite evaluation/instruction_suite_v1.jsonl --generations reports/qlora_instruction_outputs.jsonl --output reports/qlora_instruction_scores.json
python -m llm_systems.compare_instruction_eval --base reports/base_instruction_scores.json --adapted reports/qlora_instruction_scores.json --output reports/qlora_vs_base.json
```

## Serving foundation

`llm_systems.api` exposes `/healthz`, `/metrics`, and `/v1/generate`. It supports request limits, model/adaptor routing and server-sent-event streaming. It starts with deterministic mocks; setting the documented local paths loads a real local backend. `/healthz` identifies whether each backend is mock or local. See [SERVING_GUIDE.md](docs/SERVING_GUIDE.md) for its authentication, adapter-allowlist and deployment boundary.

To enable the real Mini-GPT backend, point to a local trained checkpoint before starting Uvicorn:

```powershell
$env:MINI_GPT_ROOT = "..\\mini-gpt"
$env:MINI_GPT_CHECKPOINT = "..\\mini-gpt\\checkpoints\\small_tinystories_continue_low_lr\\model_best.pt"
uvicorn llm_systems.api:app --reload
```

The Mistral backend is implemented and loads a local base model or local adapter when `QLORA_ROOT`, `QLORA_CONFIG`, and optionally `QLORA_ADAPTER` are supplied. It intentionally defaults to deterministic mock backends when these paths are absent, keeping a clean checkout runnable without model weights. Benchmark with `python -m llm_systems.load_benchmark --output reports/api_load.json --concurrency 1 --requests 20`, then repeat for `2`, `4`, and `8`; report p50/p95/p99 with hardware and prompt/output lengths.

For blind review, export each system separately and randomize the review-sheet row order before annotation:

```powershell
python -m llm_systems.review_export --suite evaluation/instruction_suite_v1.jsonl --generations reports/base_instruction_outputs.jsonl --system-label "System A" --output reports/review_a.csv
```

## Reproducibility and production evidence

- `python -m llm_systems.resume_audit` compares uninterrupted and resumed Mini-GPT traces at a declared loss tolerance. The GPU tiny-fixture audit now records 34 compared points with a maximum loss difference of `0.0` at tolerance `1e-6`; it verifies epoch-boundary resumption, not arbitrary mid-batch recovery.
- `python -m llm_systems.preference` computes a blinded adapted-system win rate and 95% bootstrap interval from human votes.
- `python -m llm_systems.load_benchmark` measures concurrent API p50/p95 latency.
- `python -m llm_systems.build_report` creates a report that leaves missing experiments explicitly pending.

The routing policy is intentionally simple and inspectable: story continuations route to Mini-GPT, instruction-shaped requests route to an available adapter, and other requests route to base Mistral. It must be evaluated, not assumed optimal.
