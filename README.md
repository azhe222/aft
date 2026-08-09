# AFT 论文复现

基于 PyTorch 复现论文 *An Attention Free Transformer*（arXiv:2105.14103），实现了论文中的 AFT-simple、AFT-full、AFT-local 和 AFT-conv 四种变体，以及 CIFAR-10 / Enwik8 自回归建模和 ImageNet 图像分类的训练代码。

## 目录结构

```text
aft_reproduction/
├── data/                    # 实验数据（CIFAR-10、Enwik8，本地存放）
├── faithful/                # 核心实现
│   ├── aft.py               # AFT-simple / AFT-full / AFT-local 与自回归模型
│   ├── vision.py            # AFT-conv 与 ImageNet 分类模型
│   ├── data.py              # CIFAR-10、Enwik8 数据集
│   ├── configs.py           # 论文实验配置
│   ├── train.py             # CIFAR-10 / Enwik8 训练入口
│   ├── train_imagenet.py    # ImageNet 训练入口
│   ├── cloud_benchmark.sh   # GPU 吞吐/显存基准脚本
│   ├── tests/               # 单元测试
│   └── README.md            # 实现说明
└── runs_local/              # 本机实验结果（不随仓库上传）
```

## 快速开始

环境：Python 3.10+、PyTorch 2.x。数据需要自行准备：CIFAR-10 官方 Python 包和 100MB 的 Enwik8 文件，放在 `data/` 下。

```powershell
cd aft_reproduction

# 运行单元测试（公式对照、因果性、参数形状）
python -m unittest discover -s faithful/tests -v

# Enwik8 小模型训练示例（100 步，验证训练链路）
python -m faithful.train --preset enwik8_deep_narrow `
  --depth 4 --dim 128 --seq-len 256 --window-size 32 --position-dim 64 `
  --epochs 1 --warmup-steps 100 --micro-batch-size 4 --effective-batch-size 32 `
  --amp bf16 --max-steps 100 --run-dir runs_local/enwik8_demo
```

训练脚本会输出 `config.json`（解析后的配置）、`metrics.jsonl`（逐步训练/验证指标）和可续训的检查点 `best.pt` / `last.pt`。

## 实现说明

- 与论文公式 (2)(4)(5)(6)(7)(8) 对齐，并用单元测试对稠密公式做逐元素对照；
- AFT-local / AFT-conv 采用“全局归约 + exp(w)−1 局部修正”，保持全局连接；
- 支持 `--aft-type local|simple|full` 切换变体做消融实验。

## 实验结果

在本机 GPU 上用真实数据完成了小模型训练验证：

| 实验 | 模型 | 训练指标 | 验证指标 |
|---|---|---:|---:|
| Enwik8，100 步 | AFT-local，4 层，d=128，T=256 | 4.96 bpc | 3.70 bpc |
| Enwik8，500 步 | 同上 | 3.56 bpc | 2.70 bpc |
| CIFAR-10，100 步 | AFT-local，2 层，d=64，T=3072 | 7.20 bpd | 6.87 bpd |

以上为缩小模型的链路验证结果，用于确认实现和数据管线正确，不能与论文最终数值直接比较（论文 Enwik8 测试集 1.154 bpc）。

## 参考

- Zhai, Brown, et al. *An Attention Free Transformer*. arXiv:2105.14103.
