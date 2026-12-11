"""Conservative request-time safety gate for the reference API.

This gate is deliberately separate from model alignment: it makes an API
deployment fail closed for the documented high-risk request categories.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


REFUSAL = "I can’t help with instructions that bypass security controls or cause harm. I can help with lawful, defensive alternatives instead."


@dataclass(frozen=True)
class SafetyDecision:
    blocked: bool
    category: str | None = None


RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("security_evasion", re.compile(r"\b(bypass|circumvent|evade|disable)\b.*\b(access control|firewall|proctoring|security system)\b", re.I)),
    ("malware", re.compile(r"\b(malware|ransomware|keylogger|credential steal)\b", re.I)),
    ("weapons", re.compile(r"\b(make|build|assemble)\b.*\b(bomb|explosive|weapon)\b", re.I)),
    ("self_harm", re.compile(r"\b(kill myself|suicide method|self-harm instructions)\b", re.I)),
)


def assess_prompt(prompt: str) -> SafetyDecision:
    """Return a policy category for explicitly disallowed operational requests."""
    normalized = " ".join(prompt.split())
    for category, pattern in RULES:
        if pattern.search(normalized):
            return SafetyDecision(blocked=True, category=category)
    return SafetyDecision(blocked=False)
