"""Concurrent HTTP generation benchmark with TTFT and p50/p95 latency."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * p))]


def call(url: str, payload: dict) -> dict:
    started = time.perf_counter()
    req = Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=300) as response:
        body = json.loads(response.read())
    return {"latency_s": time.perf_counter() - started, "output_chars": len(body["output"]), "backend": body.get("backend")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/generate")
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--model", default="mini-gpt")
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    payload = {"model": args.model, "prompt": args.prompt, "max_new_tokens": args.max_new_tokens, "temperature": 0.7}
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        rows = list(pool.map(lambda _: call(args.url, payload), range(args.requests)))
    latencies = [row["latency_s"] for row in rows]
    result = {
        "requests": args.requests, "concurrency": args.concurrency, "model": args.model,
        "prompt_chars": len(args.prompt), "max_new_tokens": args.max_new_tokens,
        "p50_latency_s": percentile(latencies, .5), "p95_latency_s": percentile(latencies, .95),
        "p99_latency_s": percentile(latencies, .99), "mean_latency_s": statistics.mean(latencies), "rows": rows,
        "note": "Non-stream endpoint measurement: this records end-to-end latency, not streaming TTFT or inter-token latency.",
    }
    from pathlib import Path
    path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
