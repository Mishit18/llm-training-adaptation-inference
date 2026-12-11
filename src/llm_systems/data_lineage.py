"""Small, dependency-free dataset lineage tools for reproducible LLM experiments."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def canonical(record: dict) -> str:
    return json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_jsonl(path: Path, text_fields: list[str]) -> dict[str, object]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    fingerprints = [hashlib.sha256(canonical(row).encode()).hexdigest() for row in rows]
    lengths = [sum(len(str(row.get(field, "")).split()) for field in text_fields) for row in rows]
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "records": len(rows),
        "duplicate_records": len(rows) - len(set(fingerprints)),
        "text_fields": text_fields,
        "word_count": {"min": min(lengths, default=0), "max": max(lengths, default=0), "mean": sum(lengths) / len(lengths) if lengths else 0},
    }


def overlap_by_prompt(training_path: Path, suite_path: Path) -> list[str]:
    """Exact normalized overlap check; near-duplicate checks belong in a later embedding job."""
    training = {canonical(json.loads(line)) for line in training_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    overlaps = []
    for line in suite_path.read_text(encoding="utf-8").splitlines():
        if line.strip() and canonical(json.loads(line)) in training:
            overlaps.append(hashlib.sha256(line.encode()).hexdigest())
    return overlaps


def shingles(text: str, width: int = 3) -> set[tuple[str, ...]]:
    words = text.casefold().split()
    return {tuple(words[i:i + width]) for i in range(max(0, len(words) - width + 1))}


def near_duplicate_pairs(path: Path, text_fields: list[str], threshold: float = 0.85) -> list[tuple[int, int, float]]:
    """Small-corpus Jaccard detector. For millions of rows use MinHash/LSH instead."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    features = [shingles(" ".join(str(row.get(field, "")) for field in text_fields)) for row in rows]
    matches = []
    for i, left in enumerate(features):
        for j, right in enumerate(features[:i]):
            union = left | right
            similarity = len(left & right) / len(union) if union else 1.0
            if similarity >= threshold:
                matches.append((j, i, similarity))
    return matches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--text-fields", nargs="+", default=["instruction", "input", "output"])
    parser.add_argument("--suite", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = inspect_jsonl(args.dataset, args.text_fields)
    report["near_duplicate_pairs_jaccard_085"] = len(near_duplicate_pairs(args.dataset, args.text_fields))
    if args.suite:
        report["exact_overlap_with_instruction_suite"] = len(overlap_by_prompt(args.dataset, args.suite))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
