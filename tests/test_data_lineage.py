import json

from llm_systems.data_lineage import inspect_jsonl, near_duplicate_pairs


def test_jsonl_inspection_detects_exact_duplicate(tmp_path):
    dataset = tmp_path / "data.jsonl"
    dataset.write_text("\n".join(json.dumps(row) for row in [
        {"instruction": "Say hi", "output": "Hi"},
        {"instruction": "Say hi", "output": "Hi"},
        {"instruction": "Say bye", "output": "Bye"},
    ]) + "\n", encoding="utf-8")
    report = inspect_jsonl(dataset, ["instruction", "output"])
    assert report["records"] == 3
    assert report["duplicate_records"] == 1
    assert len(report["sha256"]) == 64


def test_near_duplicate_detection(tmp_path):
    dataset = tmp_path / "data.jsonl"
    dataset.write_text('{"instruction":"summarize the quarterly revenue report today"}\n{"instruction":"summarize the quarterly revenue report today"}\n', encoding="utf-8")
    assert len(near_duplicate_pairs(dataset, ["instruction"])) == 1
