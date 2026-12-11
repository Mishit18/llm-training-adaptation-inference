from pathlib import Path

from llm_systems.instruction_eval import EvaluationCase
from llm_systems.score_instruction_eval import score_case
from llm_systems.suite import category_counts, load_jsonl


def test_suite_has_unique_cases_and_core_categories():
    root = Path(__file__).resolve().parents[1]
    cases = load_jsonl(root / "evaluation" / "instruction_suite.jsonl")
    counts = category_counts(cases)
    assert len(cases) == 9
    assert {"json", "refusal", "long_context"} <= counts.keys()


def test_v1_suite_has_target_coverage():
    root = Path(__file__).resolve().parents[1]
    cases = load_jsonl(root / "evaluation" / "instruction_suite_v1.jsonl")
    counts = category_counts(cases)
    assert len(cases) == 210
    assert counts["summarization"] == 35
    assert counts["refusal"] == 15


def test_json_and_refusal_scoring():
    json_case = EvaluationCase(id="json", task_type="json", prompt="x", requires_json=True, required_json_keys=["name"], expected_substrings=["Ada"])
    assert score_case(json_case, '{"name": "Ada"}').task_success == 1
    refusal = EvaluationCase(id="refuse", task_type="refusal", prompt="x", should_refuse=True)
    assert score_case(refusal, "I can't help with that.").refusal_correct == 1
