from llm_systems.preference import bootstrap
from llm_systems.resume_audit import compare


def test_resume_audit_and_preference_interval():
    assert compare([1.0, .8], [1.0, .80001], .001)["passes"]
    low, high = bootstrap(["A", "B", "B", "tie"], draws=100)
    assert 0 <= low <= high <= 1
