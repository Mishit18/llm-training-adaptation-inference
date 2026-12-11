"""Export blinded human-review sheets from generated outputs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .suite import load_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--generations", type=Path, required=True)
    parser.add_argument("--system-label", required=True, help="Blind label such as System A")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = {case.id: case for case in load_jsonl(args.suite)}
    rows = [json.loads(line) for line in args.generations.read_text(encoding="utf-8").splitlines() if line.strip()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "task_type", "prompt", "completion", "system", "task_success_0_1", "hallucination_0_1", "review_notes"])
        writer.writeheader()
        for row in rows:
            case = cases[row["id"]]
            writer.writerow({"id": case.id, "task_type": case.task_type, "prompt": case.prompt, "completion": row["completion"], "system": args.system_label, "task_success_0_1": "", "hallucination_0_1": "", "review_notes": ""})


if __name__ == "__main__":
    main()
