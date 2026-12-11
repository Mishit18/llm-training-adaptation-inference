"""Decode a completed paired blind-review sheet after annotation is complete."""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path


def interval(votes: list[str], draws: int = 5000, seed: int = 17) -> list[float]:
    decisive = [vote for vote in votes if vote in {"adapted", "base"}]
    if not decisive:
        return [0.0, 0.0]
    rng, n = random.Random(seed), len(decisive)
    rates = sorted(sum(decisive[rng.randrange(n)] == "adapted" for _ in range(n)) / n for _ in range(draws))
    return [rates[int(.025 * draws)], rates[int(.975 * draws)]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    mapping = {row["id"]: row for row in json.loads(args.key.read_text(encoding="utf-8"))["rows"]}
    decoded, rubric = [], {name: [] for name in ("factual_support_0_1", "relevance_0_1", "completeness_0_1")}
    with args.review.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            choice = row["preference"].strip().upper()
            if choice not in {"A", "B", "TIE"}:
                continue
            system = "tie" if choice == "TIE" else mapping[row["id"]][choice]
            decoded.append(system)
            for field in rubric:
                if row.get(field, "").strip() in {"0", "1"}:
                    rubric[field].append(int(row[field]))
    decisive = [vote for vote in decoded if vote != "tie"]
    result = {
        "review_count": len(decoded), "decisive_count": len(decisive), "ties": decoded.count("tie"),
        "adapted_wins": decoded.count("adapted"), "base_wins": decoded.count("base"),
        "adapted_win_rate_excluding_ties": decoded.count("adapted") / len(decisive) if decisive else None,
        "adapted_win_rate_ci_95": interval(decoded),
        "preferred_response_rubric_mean": {field: sum(values)/len(values) if values else None for field, values in rubric.items()},
        "method": "Human annotations from blinded A/B pairs; display order randomized per case. One reviewer unless separately recorded.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
