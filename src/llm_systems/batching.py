"""Compatibility-aware micro-batching; the backend supplies one batch executor."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class BatchRequest:
    request_id: str
    model: str
    adapter: str | None
    max_new_tokens: int
    temperature: float
    prompt: str


def compatible_key(request: BatchRequest) -> tuple[str, str | None, int, float]:
    return request.model, request.adapter, request.max_new_tokens, request.temperature


def group_requests(requests: list[BatchRequest], max_batch_size: int) -> list[list[BatchRequest]]:
    groups: dict[tuple[str, str | None, int, float], list[BatchRequest]] = {}
    for request in requests:
        groups.setdefault(compatible_key(request), []).append(request)
    return [group[i:i + max_batch_size] for group in groups.values() for i in range(0, len(group), max_batch_size)]
