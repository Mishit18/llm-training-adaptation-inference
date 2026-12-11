"""Blind human-preference aggregation with a paired bootstrap interval."""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path


def win_rate(votes: list[str]) -> float:
    decisive = [vote for vote in votes if vote in {"A", "B"}]
    return decisive.count("B") / len(decisive) if decisive else 0.0


def bootstrap(votes: list[str], draws: int = 2000, seed: int = 17) -> list[float]:
    decisive = [vote for vote in votes if vote in {"A", "B"}]
    if not decisive:
        return [0.0, 0.0]
    rng = random.Random(seed); n = len(decisive)
    samples = sorted(win_rate([decisive[rng.randrange(n)] for _ in range(n)]) for _ in range(draws))
    return [samples[int(.025 * draws)], samples[int(.975 * draws)]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--votes", type=Path, required=True, help="CSV with column preference: A, B, or tie; B is the adapted system")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.votes.open(encoding="utf-8") as handle:
        votes = [row["preference"].strip() for row in csv.DictReader(handle)]
    result = {"review_count": len(votes), "adapted_win_rate_excluding_ties": win_rate(votes), "adapted_win_rate_ci_95": bootstrap(votes), "ties": votes.count("tie")}
    args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
