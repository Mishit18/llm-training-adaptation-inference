"""Measure SSE time-to-first-token and inter-token intervals from the local API."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * p))]


def stream_once(url: str, payload: dict) -> dict:
    started = time.perf_counter()
    request = Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    arrivals: list[float] = []
    with urlopen(request, timeout=600) as response:
        for raw in response:
            line = raw.decode().strip()
            if line.startswith("data: ") and line != "data: [DONE]":
                data = json.loads(line[6:])
                if "delta" in data:
                    arrivals.append(time.perf_counter())
    return {
        "ttft_s": (arrivals[0] - started) if arrivals else None,
        "latency_s": time.perf_counter() - started,
        "chunks": len(arrivals),
        "mean_inter_token_s": sum(b - a for a, b in zip(arrivals, arrivals[1:])) / max(1, len(arrivals) - 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/generate")
    parser.add_argument("--model", default="mistral-7b")
    parser.add_argument("--adapter")
    parser.add_argument("--requests", type=int, default=3)
    parser.add_argument("--prompt", default="Explain gradient descent in two short sentences.")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = {"model": args.model, "adapter": args.adapter, "prompt": args.prompt, "max_new_tokens": args.max_new_tokens, "temperature": .7, "stream": True}
    rows = [stream_once(args.url, payload) for _ in range(args.requests)]
    ttfts = [row["ttft_s"] for row in rows if row["ttft_s"] is not None]
    report = {"model": args.model, "adapter": args.adapter, "requests": args.requests, "prompt_chars": len(args.prompt), "max_new_tokens": args.max_new_tokens, "p50_ttft_s": percentile(ttfts, .5), "p95_ttft_s": percentile(ttfts, .95), "mean_ttft_s": sum(ttfts) / len(ttfts), "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
