# ROCm Batch Sizer

ROCm Batch Sizer is a small Python CLI that recommends safe batch sizes for AMD ROCm inference and fine-tuning workloads using model profiles, available VRAM, and observed activation overhead.

It helps developers avoid out-of-memory runs on AMD Instinct GPUs by turning simple model metadata into practical batch-size recommendations.

## Features

- Estimate per-GPU batch limits from VRAM, model size, precision, and activation ratio
- Compare FP16/BF16/INT8-style memory footprints
- Detect unsafe configs before launch
- Produce CLI and JSON reports
- Includes AMD MI300-style example profiles
- Dependency-free and easy to run in CI or cloud-init scripts

## Quick start

```bash
python -m rocm_batch_sizer examples/models.csv --gpu-vram-gb 192 --reserved-vram-gb 12
python -m rocm_batch_sizer examples/models.csv --json report.json
```

## Model CSV

```csv
model,parameters_b,precision,sequence_length,activation_ratio,target_util_pct
llama-8b,8,bf16,4096,0.35,88
mistral-7b,7,fp16,8192,0.42,85
```

## AMD Cloud use

Credits would be used to validate predictions on AMD ROCm GPUs by running controlled inference/fine-tuning jobs across MI300X memory sizes and comparing predicted vs observed OOM thresholds.

## License

MIT
