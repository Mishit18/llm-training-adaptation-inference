"""Record CUDA allocation/reservation around load, generation, and cleanup hooks."""
from __future__ import annotations

import json
import argparse
import gc
import os
from pathlib import Path


def snapshot(torch) -> dict[str, int | bool]:
    return {"cuda_available": torch.cuda.is_available(), "allocated_bytes": torch.cuda.memory_allocated() if torch.cuda.is_available() else 0, "reserved_bytes": torch.cuda.memory_reserved() if torch.cuda.is_available() else 0}


def write_snapshots(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(rows, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure a local Mini-GPT load/generate/cleanup lifecycle.")
    parser.add_argument("--mini-gpt-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    import torch
    from .serving import MiniGPTBackend
    rows = [{"stage": "before_load", **snapshot(torch)}]
    backend = MiniGPTBackend(args.mini_gpt_root, args.checkpoint)
    rows.append({"stage": "after_load", **snapshot(torch)})
    output = "".join(backend.generate(args.prompt, max_new_tokens=args.max_new_tokens, temperature=.7, adapter=None))
    rows.append({"stage": "after_generate", "output_chars": len(output), **snapshot(torch)})
    del backend
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    rows.append({"stage": "after_cleanup", **snapshot(torch)})
    write_snapshots(args.output, rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
