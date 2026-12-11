"""Explicit, explainable model-routing policy for the two-model system."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Route:
    model: str
    adapter: str | None
    reason: str


def choose_route(prompt: str, *, adapter_available: bool) -> Route:
    text = prompt.casefold()
    if any(term in text for term in ("once upon", "write a short story", "continue this story")):
        return Route("mini-gpt", None, "Short story completion is within Mini-GPT's TinyStories domain.")
    if adapter_available and any(term in text for term in ("### instruction", "return json", "extract", "summarize", "classify")):
        return Route("mistral-7b", "default", "Instruction-shaped request routed to the available adapted model.")
    return Route("mistral-7b", None, "General request routed to the base general-purpose model.")
