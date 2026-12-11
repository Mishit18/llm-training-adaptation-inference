"""Backend-neutral generation, token limits, and request telemetry."""
from __future__ import annotations

import time
import sys
import threading
from pathlib import Path
from dataclasses import asdict, dataclass
from typing import Iterator, Protocol


class GeneratorBackend(Protocol):
    def generate(self, prompt: str, *, max_new_tokens: int, temperature: float, adapter: str | None) -> Iterator[str]: ...


class EchoBackend:
    """Deterministic backend used only for contract tests and local API smoke tests."""
    def generate(self, prompt: str, *, max_new_tokens: int, temperature: float, adapter: str | None) -> Iterator[str]:
        reply = f"[mock:{adapter or 'base'}] {prompt[:max_new_tokens]}"
        for token in reply.split(" "):
            yield token + " "


class MiniGPTBackend:
    """Optional local backend for a trained Mini-GPT checkpoint.

    The source implementation remains in the Mini-GPT repository. This adapter
    only loads it, preserving one audited implementation of model generation.
    """
    def __init__(self, mini_gpt_root: Path, checkpoint: Path) -> None:
        self.root = mini_gpt_root
        self.checkpoint = checkpoint
        sys.path.insert(0, str(mini_gpt_root))
        import torch
        from inference.text_generation import load_model
        from model.utils import get_device
        from tokenizer.tokenizer import create_tokenizer
        self.torch = torch
        self.device = get_device()
        self.tokenizer = create_tokenizer()
        self.model = load_model(str(checkpoint), self.device)

    def generate(self, prompt: str, *, max_new_tokens: int, temperature: float, adapter: str | None) -> Iterator[str]:
        if adapter is not None:
            raise ValueError("Mini-GPT adapter selection is not wired into this serving backend")
        encoded = self.torch.tensor([self.tokenizer.encode(prompt)], device=self.device)
        with self.torch.no_grad():
            output = self.model.generate(encoded, max_new_tokens=max_new_tokens, temperature=temperature, top_k=50, top_p=0.95, use_cache=True)
        completion = self.tokenizer.decode(output[0].tolist())[len(prompt):].strip()
        for token in completion.split(" "):
            yield token + " "


class MistralQLoRABackend:
    """Optional Mistral base/adapter backend reusing the audited QLoRA loader."""
    def __init__(self, qlora_root: Path, config: Path, adapter_dir: Path | None = None) -> None:
        sys.path.insert(0, str(qlora_root))
        from src.evaluate import load_eval_model
        self.torch = __import__("torch")
        _, self.model, self.tokenizer = load_eval_model(str(config), str(adapter_dir) if adapter_dir else None)
        self.adapter_name = str(adapter_dir) if adapter_dir else None

    def generate(self, prompt: str, *, max_new_tokens: int, temperature: float, adapter: str | None) -> Iterator[str]:
        if adapter and adapter != self.adapter_name:
            raise ValueError("Only the adapter loaded at process startup can be selected")
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        from transformers import TextIteratorStreamer
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        kwargs = dict(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                      pad_token_id=self.tokenizer.eos_token_id, streamer=streamer)

        def worker() -> None:
            with self.torch.inference_mode():
                self.model.generate(**kwargs)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        yield from streamer
        thread.join()


@dataclass
class RequestMetric:
    model: str
    adapter: str | None
    prompt_chars: int
    generated_chars: int
    latency_s: float
    time_to_first_token_s: float


class MetricsStore:
    def __init__(self) -> None:
        self.rows: list[RequestMetric] = []

    def record(self, metric: RequestMetric) -> None:
        self.rows.append(metric)

    def summary(self) -> dict[str, float | int]:
        if not self.rows:
            return {"requests": 0, "mean_latency_s": 0.0, "mean_ttft_s": 0.0}
        return {
            "requests": len(self.rows),
            "mean_latency_s": sum(row.latency_s for row in self.rows) / len(self.rows),
            "mean_ttft_s": sum(row.time_to_first_token_s for row in self.rows) / len(self.rows),
        }


def collect(backend: GeneratorBackend, prompt: str, *, model: str, adapter: str | None, max_new_tokens: int, temperature: float, metrics: MetricsStore) -> str:
    started = time.perf_counter()
    first: float | None = None
    chunks: list[str] = []
    for chunk in backend.generate(prompt, max_new_tokens=max_new_tokens, temperature=temperature, adapter=adapter):
        if first is None:
            first = time.perf_counter()
        chunks.append(chunk)
    ended = time.perf_counter()
    answer = "".join(chunks).strip()
    metrics.record(RequestMetric(model, adapter, len(prompt), len(answer), ended - started, (first or ended) - started))
    return answer
