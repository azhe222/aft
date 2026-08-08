#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

python - <<'PY'
import torch
print({
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0),
    "vram_gb": torch.cuda.get_device_properties(0).total_memory / 1024**3,
    "bf16": torch.cuda.is_bf16_supported(),
})
PY

mkdir -p faithful/cloud_runs

python -m unittest discover -s faithful/tests -v

echo '=== Enwik8 paper model: micro-batch 8 ==='
python -m faithful.train \
  --preset enwik8_deep_narrow \
  --epochs 1 \
  --micro-batch-size 8 \
  --effective-batch-size 128 \
  --amp bf16 \
  --max-steps 1 \
  --benchmark \
  --synthetic-data \
  --log-every 5 \
  --run-dir faithful/cloud_runs/enwik_mb8

echo '=== CIFAR-10 paper model: micro-batch 1, checkpointed ==='
python -m faithful.train \
  --preset cifar10_deep_narrow \
  --epochs 1 \
  --micro-batch-size 1 \
  --effective-batch-size 128 \
  --amp bf16 \
  --gradient-checkpointing \
  --max-steps 1 \
  --benchmark \
  --synthetic-data \
  --log-every 5 \
  --run-dir faithful/cloud_runs/cifar_mb1
