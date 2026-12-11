# Reproduction guide

From this repository:

```powershell
python -m pip install -e .[dev]
python -m pytest -q
python -m llm_systems.evidence
python -m llm_systems.build_report
```

For a source-tree checkout without editable installation, prefix commands with `$env:PYTHONPATH='src'`.

Run dataset lineage only on an explicitly licensed local JSONL dataset:

```powershell
python -m llm_systems.data_lineage --dataset PATH\train.jsonl --text-fields instruction input output --suite evaluation\instruction_suite_v1.jsonl --output reports\training_data_lineage.json
```

Run a real local Mini-GPT API only with the existing local checkpoint:

```powershell
$env:MINI_GPT_ROOT = '..\mini-gpt'
$env:MINI_GPT_CHECKPOINT = '..\mini-gpt\checkpoints\small_tinystories_continue_low_lr\model_best.pt'
uvicorn llm_systems.api:app --host 127.0.0.1 --port 8000
python -m llm_systems.load_benchmark --concurrency 1 --requests 20 --output reports\api_load_c1.json
```

The expensive optional work is unquantized Mistral LoRA training, full Mistral API load tests, 60M scaling, a controlled resume run, comprehensive ablations and blinded human review. These commands do not claim those artifacts already exist.
