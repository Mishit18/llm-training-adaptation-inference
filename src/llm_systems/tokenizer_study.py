"""Bounded two-tokenizer study on the same local TinyStories sample."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def summarize(name: str, encode, texts: list[str], vocab_size: int) -> dict:
    started = time.perf_counter()
    lengths = [len(encode(text)) for text in texts]
    elapsed = time.perf_counter() - started
    words = sum(len(text.split()) for text in texts)
    ordered = sorted(lengths)
    return {"name": name, "vocab_size": vocab_size, "examples": len(texts), "tokens": sum(lengths),
            "tokens_per_word": sum(lengths) / max(1, words), "p50_sequence_tokens": ordered[len(ordered)//2],
            "p95_sequence_tokens": ordered[int(.95 * (len(ordered)-1))], "encoding_examples_per_s": len(texts)/max(elapsed, 1e-9)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mini-gpt-root", type=Path, required=True)
    parser.add_argument("--mistral-model", default="mistralai/Mistral-7B-v0.3")
    parser.add_argument("--examples", type=int, default=500)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.mini_gpt_root))
    from tokenizer.tokenizer import create_tokenizer
    from data.dataset import load_sample_data
    from transformers import AutoTokenizer
    mini = create_tokenizer()
    texts, _, metadata = load_sample_data(mini, num_train=args.examples, num_val=1, dataset_name="tinystories", return_metadata=True)
    mistral = AutoTokenizer.from_pretrained(args.mistral_model, use_fast=True)
    report = {"dataset": "tinystories", "sample_size": len(texts), "sample_synthetic": metadata["synthetic"],
              "tokenizers": [summarize("mini_gpt_compatible", mini.encode, texts, mini.vocab_size), summarize("mistral_compatible", lambda text: mistral.encode(text, add_special_tokens=False), texts, mistral.vocab_size)],
              "scope": "Compression/throughput study only. Perplexity and training results remain tokenizer-specific."}
    args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(report, indent=2), encoding="utf-8"); print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
