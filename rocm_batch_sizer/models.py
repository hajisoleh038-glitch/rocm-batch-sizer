from __future__ import annotations

from dataclasses import dataclass


PRECISION_BYTES = {"fp32": 4.0, "fp16": 2.0, "bf16": 2.0, "int8": 1.0, "fp8": 1.0}


@dataclass(frozen=True)
class ModelProfile:
    model: str
    parameters_b: float
    precision: str
    sequence_length: int
    activation_ratio: float
    target_util_pct: float

    @property
    def weight_gb(self) -> float:
        return self.parameters_b * PRECISION_BYTES.get(self.precision.lower(), 2.0)
