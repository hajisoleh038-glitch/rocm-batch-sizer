from __future__ import annotations

import csv
from pathlib import Path

from .models import ModelProfile


def parse_models(path: str | Path) -> list[ModelProfile]:
    profiles = []
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"model", "parameters_b", "precision", "sequence_length", "activation_ratio", "target_util_pct"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"missing model columns: {', '.join(sorted(missing))}")
        for row in reader:
            profiles.append(ModelProfile(
                model=row["model"].strip(),
                parameters_b=float(row["parameters_b"]),
                precision=row["precision"].strip().lower(),
                sequence_length=int(float(row["sequence_length"])),
                activation_ratio=float(row["activation_ratio"]),
                target_util_pct=float(row["target_util_pct"]),
            ))
    return profiles
