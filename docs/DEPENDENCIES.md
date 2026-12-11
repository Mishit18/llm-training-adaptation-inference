# External dependencies and standalone boundary

This repository contains shared evaluation, serving and governance code. It does not redistribute model weights, datasets, or the source-model implementations.

To run with real backends, place compatible source repositories adjacent to this checkout:

```text
parent/
  llm-training-adaptation-inference/
  mini-gpt/
  mistral-7b-qlora-lora-finetuning/
```

Set `MINI_GPT_ROOT` and `MINI_GPT_CHECKPOINT` for Mini-GPT, or `QLORA_ROOT`, `QLORA_CONFIG`, and `QLORA_ADAPTER` for Mistral. Without these explicit local paths, the API intentionally uses deterministic mocks. This permits API and unit-test development without downloading multi-gigabyte model weights, but it is not standalone end-to-end reproducibility.

Model weights must be acquired from their original publishers under their own terms. Do not commit checkpoints, HF cache directories, access tokens, or data containing sensitive information.
