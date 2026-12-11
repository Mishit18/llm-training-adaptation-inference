"""Compare two scored instruction-evaluation reports with bootstrap intervals."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


METRICS = ("task_success", "format_compliance", "constraint_satisfaction", "hallucination_flag")


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def bootstrap_delta(base: list[float], adapted: list[float], draws: int = 2000, seed: int = 17) -> tuple[float, float]:
    if len(base) != len(adapted) or not base:
        raise ValueError("Paired, non-empty score arrays are required")
    rng = random.Random(seed)
    n = len(base)
    samples = sorted(mean([adapted[j] - base[j] for j in (rng.randrange(n) for _ in range(n))]) for _ in range(draws))
    return samples[int(draws * 0.025)], samples[int(draws * 0.975)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapted", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = json.loads(args.base.read_text())["scores"]
    adapted = json.loads(args.adapted.read_text())["scores"]
    base_by_id = {row["id"]: row for row in base}
    adapted_by_id = {row["id"]: row for row in adapted}
    if base_by_id.keys() != adapted_by_id.keys():
        raise ValueError("Reports must contain the same case IDs")
    ids = sorted(base_by_id)
    base = [base_by_id[case_id] for case_id in ids]
    adapted = [adapted_by_id[case_id] for case_id in ids]
    result = {"case_count": len(base), "metrics": {}}
    for metric in METRICS:
        before = [float(row[metric]) for row in base]
        after = [float(row[metric]) for row in adapted]
        lo, hi = bootstrap_delta(before, after)
        result["metrics"][metric] = {"base": mean(before), "adapted": mean(after), "delta": mean(after) - mean(before), "delta_ci_95": [lo, hi]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
