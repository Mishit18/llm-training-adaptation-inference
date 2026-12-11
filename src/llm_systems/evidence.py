"""Validate that resume-facing claims have local, inspectable evidence."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MINI_GPT = ROOT.parent / "mini-gpt"
QLORA = ROOT.parent / "mistral-7b-qlora-lora-finetuning"


@dataclass(frozen=True)
class EvidenceCheck:
    label: str
    path: Path


REQUIRED = (
    EvidenceCheck("Mini-GPT model card", MINI_GPT / "reports" / "MODEL_CARD.md"),
    EvidenceCheck("Mini-GPT comparison", MINI_GPT / "reports" / "COMPARISON_REPORT.md"),
    EvidenceCheck("Mini-GPT best evaluation", MINI_GPT / "reports" / "evaluation_tinystories_continue_low_lr.json"),
    EvidenceCheck("QLoRA final report", QLORA / "reports" / "FINAL_REPORT.md"),
    EvidenceCheck("QLoRA adapter evaluation", QLORA / "reports" / "eval_adapter_1000.json"),
    EvidenceCheck("QLoRA base evaluation", QLORA / "reports" / "eval_base_1000.json"),
)


def validate() -> list[str]:
    """Return human-readable failures; an empty list means artifacts are present."""
    failures = [f"Missing {item.label}: {item.path}" for item in REQUIRED if not item.path.is_file()]
    if failures:
        return failures

    mini = json.loads((MINI_GPT / "reports" / "evaluation_tinystories_continue_low_lr.json").read_text())
    if mini.get("synthetic") is True:
        failures.append("Mini-GPT best evaluation is marked synthetic and cannot support a resume claim.")
    if abs(float(mini.get("perplexity", 0)) - 9.82) > 0.01:
        failures.append("Unexpected Mini-GPT best perplexity; review the report before reporting it.")
    pre = json.loads((MINI_GPT / "reports" / "training_summary_tinystories_20m.json").read_text())
    continuation = json.loads((MINI_GPT / "reports" / "training_summary_tinystories_continue_low_lr.json").read_text())
    staged_tokens = int(pre["tokens_trained"]) + int(continuation["tokens_trained"])
    if staged_tokens != 16_296_272:
        failures.append(f"Unexpected staged Mini-GPT token total: {staged_tokens}.")
    return failures


def main() -> int:
    failures = validate()
    if failures:
        print("EVIDENCE CHECK FAILED")
        print("\n".join(f"- {failure}" for failure in failures))
        return 1
    print("EVIDENCE CHECK PASSED")
    print("Linked Mini-GPT and QLoRA artifacts are present. Staged token total reconciled: 16,296,272.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
