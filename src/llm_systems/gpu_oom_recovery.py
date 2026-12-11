"""Deliberately trigger a bounded CUDA allocator OOM, then verify cache recovery."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

from .gpu_lifecycle import snapshot, write_snapshots


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fraction", type=float, default=1.25, help="Fraction of total VRAM to request.")
    args = parser.parse_args()
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the OOM-recovery test")
    rows = [{"stage": "before", **snapshot(torch)}]
    total = torch.cuda.get_device_properties(0).total_memory
    caught = False
    allocation = None
    try:
        # uint8 provides an explicit requested-byte count and avoids model-specific behaviour.
        allocation = torch.empty(int(total * args.fraction), dtype=torch.uint8, device="cuda")
        allocation.fill_(1)
    except torch.cuda.OutOfMemoryError:
        caught = True
        rows.append({"stage": "after_oom", **snapshot(torch)})
    finally:
        del allocation
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    rows.append({"stage": "after_cleanup", "oom_caught": caught, **snapshot(torch)})
    write_snapshots(args.output, rows)
    if not caught:
        raise SystemExit("OOM was not triggered; increase --fraction")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
