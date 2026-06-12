from __future__ import annotations

from .models import ModelProfile


def activation_gb_per_batch(profile: ModelProfile) -> float:
    sequence_factor = max(0.25, profile.sequence_length / 4096)
    return max(0.05, profile.weight_gb * profile.activation_ratio * sequence_factor / 16.0)


def size_one(profile: ModelProfile, gpu_vram_gb: float, reserved_vram_gb: float) -> dict[str, object]:
    usable = max(0.0, gpu_vram_gb - reserved_vram_gb) * min(0.98, profile.target_util_pct / 100.0)
    remaining = usable - profile.weight_gb
    per_batch = activation_gb_per_batch(profile)
    max_batch = int(remaining // per_batch) if remaining > 0 else 0
    flags = []
    if max_batch <= 0:
        flags.append("does_not_fit")
    elif max_batch < 4:
        flags.append("tight_memory")
    else:
        flags.append("safe")
    return {
        "model": profile.model,
        "precision": profile.precision,
        "weight_gb": round(profile.weight_gb, 3),
        "activation_gb_per_batch": round(per_batch, 3),
        "recommended_max_batch": max_batch,
        "usable_vram_gb": round(usable, 3),
        "flags": flags,
    }


def size_models(profiles: list[ModelProfile], gpu_vram_gb: float = 192.0, reserved_vram_gb: float = 12.0) -> dict[str, object]:
    rows = [size_one(profile, gpu_vram_gb, reserved_vram_gb) for profile in profiles]
    return {
        "gpu_vram_gb": gpu_vram_gb,
        "reserved_vram_gb": reserved_vram_gb,
        "model_count": len(rows),
        "models": rows,
    }


def render(report: dict[str, object]) -> str:
    lines = [
        "ROCm Batch Sizer Report",
        f"GPU VRAM: {report['gpu_vram_gb']} GB",
        f"Reserved VRAM: {report['reserved_vram_gb']} GB",
        "",
    ]
    for row in report["models"]:  # type: ignore[index]
        lines.append(
            f"{row['model']} ({row['precision']}): batch={row['recommended_max_batch']}, "
            f"weights={row['weight_gb']}GB, activation/batch={row['activation_gb_per_batch']}GB, "
            f"flags={','.join(row['flags'])}"
        )
    return "\n".join(lines)
