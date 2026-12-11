"""Load, validate, and scale a fixed held-out instruction suite."""
from __future__ import annotations

import json
from pathlib import Path

from .instruction_eval import EvaluationCase


def load_jsonl(path: Path) -> list[EvaluationCase]:
    cases = [EvaluationCase.model_validate(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Suite IDs must be unique")
    if not cases:
        raise ValueError("Suite cannot be empty")
    return cases


def category_counts(cases: list[EvaluationCase]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for case in cases:
        counts[case.task_type] = counts.get(case.task_type, 0) + 1
    return counts
