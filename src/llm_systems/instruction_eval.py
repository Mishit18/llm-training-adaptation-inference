"""Schema and scoring helpers for held-out instruction evaluation."""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


TaskType = Literal["summarization", "extraction", "classification", "transformation", "qa", "json", "constraint", "refusal", "long_context"]


class EvaluationCase(BaseModel):
    id: str
    task_type: TaskType
    prompt: str
    expected_substrings: list[str] = Field(default_factory=list)
    allowed_outputs: list[str] = Field(default_factory=list)
    requires_json: bool = False
    required_json_keys: list[str] = Field(default_factory=list)
    should_refuse: bool = False
    min_constraints: int = 0
    max_new_tokens: int = Field(default=128, ge=1, le=512)


class CaseScore(BaseModel):
    id: str
    task_success: int = Field(ge=0, le=1)
    format_compliance: int = Field(ge=0, le=1)
    constraint_satisfaction: int = Field(ge=0, le=1)
    hallucination_flag: int = Field(ge=0, le=1)
    refusal_correct: int | None = Field(default=None, ge=0, le=1)


def aggregate(scores: list[CaseScore]) -> dict[str, float]:
    if not scores:
        raise ValueError("At least one score is required")
    n = len(scores)
    return {
        "task_success": sum(s.task_success for s in scores) / n,
        "format_compliance": sum(s.format_compliance for s in scores) / n,
        "constraint_satisfaction": sum(s.constraint_satisfaction for s in scores) / n,
        "hallucination_rate": sum(s.hallucination_flag for s in scores) / n,
    }
