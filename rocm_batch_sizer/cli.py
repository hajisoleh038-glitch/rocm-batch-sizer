from __future__ import annotations

import argparse
import json
from pathlib import Path

from .parser import parse_models
from .sizer import render, size_models


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Estimate safe batch sizes for AMD ROCm workloads.")
    parser.add_argument("models_csv")
    parser.add_argument("--gpu-vram-gb", type=float, default=192.0)
    parser.add_argument("--reserved-vram-gb", type=float, default=12.0)
    parser.add_argument("--json", dest="json_path")
    args = parser.parse_args(argv)
    report = size_models(parse_models(args.models_csv), args.gpu_vram_gb, args.reserved_vram_gb)
    print(render(report))
    if args.json_path:
        Path(args.json_path).write_text(json.dumps(report, indent=2) + "\n")
    return 0
