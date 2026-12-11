"""Capture prospective lineage for a named Hugging Face dataset/configuration."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--validation-size", type=int, required=True)
    parser.add_argument("--license", required=True, help="License verified from the upstream dataset card, e.g. 'CC BY-NC 4.0'.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from datasets import load_dataset
    dataset = load_dataset(args.dataset)
    split_name = "train" if "train" in dataset else next(iter(dataset))
    rows = dataset[split_name]
    # Dataset fingerprints are provided by datasets and avoid serializing a large corpus here.
    fingerprint = getattr(rows, "_fingerprint", None)
    ordered = rows.shuffle(seed=args.seed)
    validation = ordered.select(range(args.validation_size))
    training = ordered.select(range(args.validation_size, len(ordered)))
    result = {
        "schema_version": 1, "dataset": args.dataset, "source_split": split_name,
        "source_rows": len(rows), "source_fingerprint": fingerprint,
        "license_status": args.license, "split_seed": args.seed,
        "validation_rows": len(validation), "training_rows": len(training),
        "validation_fingerprint": getattr(validation, "_fingerprint", None),
        "training_fingerprint": getattr(training, "_fingerprint", None),
        "retrospective_warning": "This captures the dataset currently resolved by its name. It cannot prove the historical training bytes unless its saved source checksum matches the original run.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
