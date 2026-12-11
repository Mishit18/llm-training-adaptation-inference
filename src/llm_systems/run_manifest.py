"""Versioned, JSON-safe run manifests for every new experiment or benchmark."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _git_commit(root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build_manifest(*, run_name: str, config: dict[str, Any], dataset: dict[str, Any], seed: int | None = None) -> dict[str, Any]:
    """Capture facts available before a run; callers append measured outcomes later."""
    root = Path(__file__).resolve().parents[2]
    hardware: dict[str, Any] = {"platform": platform.platform(), "python": sys.version.split()[0]}
    try:
        import torch
        hardware.update({
            "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        })
    except ImportError:
        hardware["torch"] = None
    return {
        "schema_version": 1,
        "run_name": run_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_commit": _git_commit(root),
        "seed": seed,
        "config": config,
        "dataset": dataset,
        "environment": {"python": sys.version, "platform": platform.platform(), "cwd": os.getcwd()},
        "hardware": hardware,
        "outcomes": {"wall_clock_s": None, "gpu_hours": None, "peak_memory_bytes": None, "checkpoint_path": None, "evaluation": {}},
    }


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
