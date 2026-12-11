from llm_systems.evidence import validate
from llm_systems.evidence import REQUIRED
from llm_systems.instruction_eval import CaseScore, aggregate
from llm_systems.run_manifest import build_manifest
import pytest


def test_linked_evidence_exists():
    if not all(item.path.is_file() for item in REQUIRED):
        pytest.skip("Linked source repositories are intentionally not bundled in standalone CI.")
    assert validate() == []


def test_instruction_metrics_are_averaged():
    scores = [
        CaseScore(id="a", task_success=1, format_compliance=1, constraint_satisfaction=1, hallucination_flag=0),
        CaseScore(id="b", task_success=0, format_compliance=1, constraint_satisfaction=0, hallucination_flag=1),
    ]
    assert aggregate(scores) == {
        "task_success": 0.5,
        "format_compliance": 1.0,
        "constraint_satisfaction": 0.5,
        "hallucination_rate": 0.5,
    }


def test_run_manifest_has_reproducibility_fields():
    manifest = build_manifest(
        run_name="tiny-fixture", config={"precision": "fp32"},
        dataset={"version": "fixture-v1", "checksum": "abc", "license": "test", "tokenizer_version": "test"}, seed=7,
    )
    assert manifest["seed"] == 7
    assert manifest["hardware"]["platform"]
    assert manifest["outcomes"]["evaluation"] == {}
