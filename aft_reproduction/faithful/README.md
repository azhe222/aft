# AFT 论文忠实复现

这套实现与仓库根目录下的旧脚本隔离。旧脚本及旧权重均未覆盖，因为旧实现不含因果遮罩，历史低损失结果不能和论文比较。

## 已对齐的论文细节

- Equation (2)/(4)/(5)/(7)：AFT-full、AFT-local、AFT-simple 与因子化位置偏置。
- AFT-local 在窗口外令 `w=0`，因此仍保留全局连接；不是普通局部注意力。
- CIFAR-10：HWC 顺序的 3072 个子像素、256 类、AFT-local-256、24 层、`d=256`、位置因子维度 64、4 倍 FFN、pre-LN。
- CIFAR-10 增强：随机水平翻转，再对整幅图统一加上 `[-10,10]` 的整数并裁剪。
- Enwik8：标准 90M/5M/5M train/validation/test 划分、序列长度 1024、AFT-local-32、24 层、`d=256`、位置因子维度 256。
- 优化：AdamW、峰值学习率 `3e-3`、线性 warmup + inverse-square-root 衰减；只对 Linear 权重施加 weight decay。CIFAR/Enwik8 的 weight decay 分别为 0.1/0.5。

论文没有公开官方代码，也没有给出 warmup 步数和 CIFAR 第一个子像素的起始 token 细节。本实现把 warmup 明确设为 4000 step，并用独立 BOS token 预测 CIFAR 的全部 3072 个子像素。这两个选择会在最终差异分析中单独报告。

## 运行

从 `aft_reproduction` 目录运行：

```powershell
python -m faithful.train --preset cifar10_deep_narrow --micro-batch-size 1 --effective-batch-size 128 --amp bf16
python -m faithful.train --preset enwik8_deep_narrow --micro-batch-size 4 --effective-batch-size 128 --amp bf16
```

4090/5090 上建议先加 `--max-steps 20` 做吞吐/显存基准，再据此估算完整训练费用。`--micro-batch-size` 只影响显存与吞吐，`--effective-batch-size` 默认保持论文的 128。

纯基准可再加 `--benchmark`，它会跳过验证和检查点写入，只输出吞吐及峰值显存。

若只测 GPU 算力而不测数据读取，可再加 `--synthetic-data`。它使用确定性的等长自回归 token，只适用于吞吐和显存测试，绝不能用于报告模型质量。

做 AFT 变体消融时可用 `--aft-type local|simple|full` 覆盖预设的变体（默认跟随 preset，Enwik8/CIFAR 为 local）。

显存不足时添加 `--gradient-checkpointing`。它保持模型和数学结果不变，以额外重算换取更低的激活显存。

本地轻量验证：

```powershell
python -m unittest discover -s faithful/tests -v
python -m faithful.train --preset enwik8_deep_narrow --depth 2 --dim 32 --seq-len 64 --window-size 8 --position-dim 8 --micro-batch-size 2 --effective-batch-size 2 --amp none --max-steps 2 --eval-max-batches 2
```

训练输出写入 `runs/<preset>/`：

- `config.json`：设备、解析后的配置、参数量与 batch/AMP 信息；
- `metrics.jsonl`：逐 step/epoch 指标；
- `best.pt` / `last.pt`：可恢复的原子检查点。

ImageNet-1K 需要用户自行提供授权数据（`train/`、`val/` 的 ImageFolder 布局）。论文最佳 AFT-conv-small 配置可运行：

```powershell
python -m faithful.train_imagenet --data-dir X:\imagenet --variant small --heads 384 --kernel-size 15 --micro-batch-size 16 --effective-batch-size 1024 --amp bf16
```

该脚本使用 DeiT 的 300 epoch、AdamW、RandAugment、Mixup、CutMix、random erasing、label smoothing、warmup + cosine 配方；模型严格移除了 class token 和位置嵌入，并在末层后做全局平均池化。

实验结果、5090 实测吞吐和费用边界统一记录在仓库根目录 `README.md` 的“本机补充实验”与“云端基准与费用边界”章节。

2026-08-09 的本机补充实验（CIFAR-10 真实数据冒烟、Enwik8 变体/窗口消融、500 步收敛曲线）的完整指标见仓库根目录 `aft_reproduction/runs_local/README.md`（该目录被 .gitignore 忽略，仅存本地）。

## 论文目标

| 配置 | 训练指标 | 测试指标 |
|---|---:|---:|
| CIFAR-10 AFT-local-256, L=24, d=256 | 2.75 bpd | 2.74 bpd |
| Enwik8 AFT-local-32, L=24, d=256, T=1024 | 0.972 bpc | 1.154 bpc |
