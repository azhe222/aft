#!/usr/bin/env bash
# 云端基准脚本：在 GPU 实例上快速验证环境、跑通单元测试，并对两个论文级
# 模型各做 1 个优化步的吞吐/显存基准。
#
# 用法：在 aft_reproduction 目录执行 bash faithful/cloud_benchmark.sh
#
# 注意：
# - 基准使用 --synthetic-data（确定性合成 token），只测 GPU 算力和显存，
#   绝不代表模型质量；
# - 只有 1 个优化步，吞吐数字用于估算训练成本，不代表最终论文数值。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# 1) 打印环境信息：PyTorch/CUDA 版本、GPU 型号、显存、BF16 支持。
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

# 2) 基准输出目录。
mkdir -p faithful/cloud_runs

# 3) 先跑单元测试，确认公式/因果性/参数量核对全部通过。
python -m unittest discover -s faithful/tests -v

# 4) Enwik8 论文模型（24x256, T=1024, local-32）：micro-batch 8。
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

# 5) CIFAR-10 论文模型（24x256, T=3072, local-256）：T 太长，
#    需要梯度检查点才能在常见显存上跑，micro-batch 1。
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
