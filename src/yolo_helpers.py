from __future__ import annotations

from pathlib import Path
from typing import Any


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def ensure_directory(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def as_source(value: str) -> int | str:
    if value.isdigit():
        return int(value)
    return value


def print_metrics(metrics: Any) -> None:
    box = metrics.box
    print("\nEvaluation Metrics")
    print("------------------")
    print(f"mAP50:     {box.map50:.4f}")
    print(f"mAP50-95:  {box.map:.4f}")
    print(f"Precision: {box.mp:.4f}")
    print(f"Recall:    {box.mr:.4f}")

