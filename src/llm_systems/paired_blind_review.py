"""Create a paired A/B review sheet with randomized display order and a separate key."""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from .suite import load_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapted", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--review-output", type=Path, required=True)
    parser.add_argument("--key-output", type=Path, required=True)
    args = parser.parse_args()
    cases = {item.id: item for item in load_jsonl(args.suite)}
    base = {json.loads(line)["id"]: json.loads(line)["completion"] for line in args.base.read_text(encoding="utf-8").splitlines() if line.strip()}
    adapted = {json.loads(line)["id"]: json.loads(line)["completion"] for line in args.adapted.read_text(encoding="utf-8").splitlines() if line.strip()}
    ids = sorted(set(cases) & set(base) & set(adapted))
    rng = random.Random(args.seed); rng.shuffle(ids); ids = ids[:min(args.count, len(ids))]
    review_rows, key_rows = [], []
    for case_id in ids:
        swapped = rng.choice([False, True])
        first, second = (adapted[case_id], base[case_id]) if swapped else (base[case_id], adapted[case_id])
        review_rows.append({"id": case_id, "task_type": cases[case_id].task_type, "prompt": cases[case_id].prompt, "response_a": first, "response_b": second, "preference": "", "factual_support_0_1": "", "relevance_0_1": "", "completeness_0_1": "", "notes": ""})
        key_rows.append({"id": case_id, "A": "adapted" if swapped else "base", "B": "base" if swapped else "adapted"})
    args.review_output.parent.mkdir(parents=True, exist_ok=True)
    with args.review_output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(review_rows[0])); writer.writeheader(); writer.writerows(review_rows)
    args.key_output.write_text(json.dumps({"seed": args.seed, "rows": key_rows}, indent=2), encoding="utf-8")
    print(f"Wrote {len(review_rows)} blinded pairs. Keep {args.key_output.name} hidden from reviewers.")


if __name__ == "__main__":
    main()
