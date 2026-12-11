"""Compare uninterrupted and resumed Mini-GPT training traces without rerunning training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def extract_losses(path: Path) -> list[float]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [float(row["train_loss"]) for row in rows if "train_loss" in row]


def compare(uninterrupted: list[float], resumed: list[float], tolerance: float) -> dict[str, float | bool]:
    n = min(len(uninterrupted), len(resumed))
    if n == 0:
        raise ValueError("Both traces need train_loss values")
    max_abs_delta = max(abs(a - b) for a, b in zip(uninterrupted[:n], resumed[:n]))
    return {"compared_points": n, "max_abs_loss_delta": max_abs_delta, "tolerance": tolerance, "passes": max_abs_delta <= tolerance}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--uninterrupted", type=Path, required=True)
    parser.add_argument("--resumed", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(extract_losses(args.uninterrupted), extract_losses(args.resumed), args.tolerance)
    args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(result, indent=2))
    if not result["passes"]:
        raise SystemExit("Resume-equivalence audit failed")


if __name__ == "__main__":
    main()
