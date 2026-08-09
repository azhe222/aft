# faithful

与论文公式对齐的 AFT 实现。

## 已实现

- AFT-simple（公式 5）、AFT-full（公式 2 + 7）、AFT-local（公式 4 + 7）、AFT-conv（公式 6 + 8）；
- 因果自回归模型（CIFAR-10 / Enwik8）；
- ImageNet 分类模型（AFT-conv + DeiT 训练配方）；
- 单元测试：公式稠密对照、因果无泄漏、参数形状核对。

## 运行

```powershell
cd aft_reproduction

# 单元测试
python -m unittest discover -s faithful/tests -v

# Enwik8 训练
python -m faithful.train --preset enwik8_deep_narrow `
  --micro-batch-size 4 --effective-batch-size 32 --amp bf16

# CIFAR-10 训练
python -m faithful.train --preset cifar10_deep_narrow `
  --micro-batch-size 1 --effective-batch-size 8 --amp bf16

# 切换 AFT 变体做消融（local / simple / full）
python -m faithful.train --preset enwik8_deep_narrow --aft-type simple ...

# ImageNet（需自行准备 ImageNet-1K 数据）
python -m faithful.train_imagenet --data-dir <imagenet_path> --variant small
```

说明：

- `--micro-batch-size` 只影响显存与吞吐，`--effective-batch-size` 才是实际训练 batch；
- `--synthetic-data` 只用于 GPU 吞吐/显存基准，不能用于报告模型质量；
- `--gradient-checkpointing` 以重算换显存，数学结果不变；
- `--max-steps` 可限制优化步数，便于短测试。
