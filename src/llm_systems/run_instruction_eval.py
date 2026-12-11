"""Generate deterministic base or adapter completions using the existing QLoRA loader."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from .suite import load_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--qlora-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Skip IDs already written to output")
    parser.add_argument("--batch-size", type=int, default=1, help="Fixed-size greedy batches; use 1 for strict per-request latency")
    args = parser.parse_args()
    sys.path.insert(0, str(args.qlora_root))
    import torch
    from src.evaluate import load_eval_model

    _, model, tokenizer = load_eval_model(str(args.config), str(args.adapter_dir) if args.adapter_dir else None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    if args.resume and args.output.is_file():
        completed = {json.loads(line)["id"] for line in args.output.read_text(encoding="utf-8").splitlines() if line.strip()}
    cases = [case for case in load_jsonl(args.suite) if case.id not in completed]
    tokenizer.padding_side = "left"
    groups = defaultdict(list)
    for case in cases:
        groups[case.max_new_tokens].append(case)
    with args.output.open("a", encoding="utf-8") as handle:
      index = 0
      for max_new_tokens, group in groups.items():
       for offset in range(0, len(group), args.batch_size):
        batch = group[offset:offset + args.batch_size]
        start = time.perf_counter()
        inputs = tokenizer([case.prompt for case in batch], return_tensors="pt", padding=True).to(model.device)
        prompt_width = inputs["input_ids"].shape[1]
        ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id)
        elapsed = time.perf_counter() - start
        for row_number, case in enumerate(batch, start=1):
            completion = tokenizer.decode(ids[row_number - 1, prompt_width:], skip_special_tokens=True).strip()
            row = {"id": case.id, "completion": completion, "latency_s": elapsed / len(batch), "batch_latency_s": elapsed, "batch_size": len(batch)}
            handle.write(json.dumps(row) + "\n")
            index += 1
            print(f"[{len(completed) + index}/{len(completed) + len(cases)}] {case.id} batch={len(batch)} {elapsed:.2f}s", flush=True)
        handle.flush()


if __name__ == "__main__":
    main()
