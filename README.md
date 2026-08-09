# AFT 论文复现项目

本目录用于复现论文 **An Attention Free Transformer**（AFT，`aft.pdf`）。当前交付包含：

- 与论文公式和因果性对齐的 `faithful/` 实现；
- 真实 Enwik8 数据上的最低成本端到端训练结果；
- RTX 5090 完整论文模型的吞吐和显存基准；
- 可恢复的训练检查点与结果压缩包。

## 目录结构

```text
D:\aft\
├── aft.pdf                       # 论文原文
├── aft全文翻译.pdf                # 论文中文翻译
├── README.md                     # 本文件
└── aft_reproduction\
    ├── data\
    │   ├── cifar-10-python.tar.gz # CIFAR-10 官方 Python 数据包
    │   └── enwik8                 # 100,000,000 字节 Enwik8 数据
    ├── faithful\                 # 忠实实现（主要代码）
    │   ├── aft.py                # AFT-simple/full/local、因果模型
    │   ├── data.py               # CIFAR-10、Enwik8 与合成基准数据集
    │   ├── configs.py            # 论文配置和目标指标
    │   ├── train.py              # CIFAR-10 / Enwik8 训练入口
    │   ├── train_imagenet.py     # ImageNet AFT-conv 训练入口
    │   ├── vision.py             # AFT-conv 与视觉模型
    │   ├── tests/                # 公式、因果性和参数形状测试
    │   ├── MINIMAL_REPRODUCTION.md # 最低成本实验报告
    │   ├── REPRODUCTION_AUDIT.md   # 论文规格与差异审计
    │   └── README.md             # 忠实实现使用说明
    ├── runs_minimal/             # 本机真实 Enwik8 最小实验输出
    │   └── enwik8_deep_narrow\
    │       ├── config.json       # 解析后的实验配置
    │       ├── metrics.jsonl     # 训练/验证指标
    │       ├── best.pt           # 最佳检查点
    │       └── last.pt           # 最后检查点
    └── aft_minimal_reproduction.zip # 代码、报告和结果打包
```

## 快速验证

```powershell
cd D:\aft\aft_reproduction
python -m unittest discover -s faithful/tests -v
```

运行一个小型真实数据训练（不会租用云 GPU）：

```powershell
python -m faithful.train `
  --preset enwik8_deep_narrow `
  --data-dir D:\aft\aft_reproduction\data `
  --run-dir D:\aft\aft_reproduction\runs_minimal `
  --depth 4 --dim 128 --seq-len 256 `
  --window-size 32 --position-dim 64 `
  --epochs 1 --warmup-steps 100 `
  --micro-batch-size 4 --effective-batch-size 32 `
  --amp bf16 --max-steps 100 --log-every 10 `
  --eval-max-batches 20
```

`--synthetic-data` 仅用于完整模型吞吐/显存基准，不可用于报告模型质量。ImageNet 实验还需要用户自行提供授权的 ImageNet-1K 数据。

## 当前结果边界

最低成本实验已经验证实现、数据读取、因果训练、验证和检查点链路，但尚未完成论文规定的 100/200 epoch 全量训练，因此不能把当前小模型指标称为论文最终数值。完整结果和费用外推见 [faithful/MINIMAL_REPRODUCTION.md](aft_reproduction/faithful/MINIMAL_REPRODUCTION.md)。

## 如何阅读这个项目

如果你只想确认代码是否能工作，按下面顺序即可：

1. 阅读本文，了解目录和结果边界。
2. 阅读 aft_reproduction/faithful/REPRODUCTION_AUDIT.md，了解论文配置以及旧结果为什么被判为无效。
3. 执行 7 个单元测试，确认公式、因果性和参数形状。
4. 查看 aft_reproduction/runs_minimal/enwik8_deep_narrow/metrics.jsonl，查看真实数据训练曲线。
5. 阅读 aft_reproduction/faithful/MINIMAL_REPRODUCTION.md，查看 RTX 5090 实测速度和费用估算。

## 主要文件的职责

### 模型实现

- faithful/aft.py：实现 AFT-simple、AFT-full、AFT-local、AFT block 和自回归语言模型。AFT-local 使用“全局基准 + 局部修正”的方式避免构造完整的 T×T 矩阵。
- faithful/vision.py：实现 AFT-conv 二维位置偏置、视觉 block 和 AFT-conv-small。
- faithful/configs.py：集中保存 CIFAR-10、Enwik8 的层数、维度、序列长度、窗口大小、batch、epoch、学习率和论文目标，避免训练脚本中出现隐含配置。

### 数据和训练

- faithful/data.py：CIFAR-10 从官方 tar.gz 直接读取；Enwik8 以 memmap 方式读取；SyntheticAutoregressive 只为 GPU 基准生成形状正确的确定性 token。
- faithful/train.py：语言建模训练入口，负责数据加载、梯度累积、BF16/FP16、AdamW、warmup、验证、日志和检查点。
- faithful/train_imagenet.py：ImageNet-1K 入口，包含 DeiT 风格的 RandAugment、Mixup、CutMix、label smoothing 和 cosine schedule。
- faithful/cloud_benchmark.sh：云端环境检查、单元测试和两个完整模型的短基准脚本。它的 synthetic 模式不产生质量指标。

### 测试和报告

- faithful/tests/test_aft.py：用小张量把实现与论文公式逐项对照，并检查未来 token 不会影响前缀输出。
- faithful/REPRODUCTION_AUDIT.md：记录论文规格、实现选择、已知差异、旧结果失效原因和未完成事项。
- faithful/MINIMAL_REPRODUCTION.md：记录这次最低成本实验、本机真实数据结果、5090 吞吐、显存和费用外推。
- faithful/README.md：面向实际运行的较短使用说明。

## 结果文件怎么读

最小实验目录是 aft_reproduction/runs_minimal/enwik8_deep_narrow/：

- config.json 是最终解析后的配置，不只是命令行原文；其中包含 GPU、PyTorch 版本、参数量、micro-batch 和有效 batch。
- metrics.jsonl 是逐行 JSON。kind=train 表示训练阶段累计指标，kind=epoch 表示一个 epoch 结束后的训练和验证结果。
- best.pt 保存验证指标最好的模型，last.pt 保存最后一次更新后的模型。两者都包含模型、优化器、学习率调度器、epoch 和 optimizer step，可用于继续训练。

本次最小真实数据实验的关键数字是：

| 项目 | 数值 |
|---|---:|
| GPU | RTX 4050 Laptop |
| 模型 | AFT-local，4 层，d=128，T=256 |
| 参数量 | 1,022,976 |
| 优化步 | 100 |
| 训练耗时 | 20.795 秒 |
| 训练指标 | 7.708 → 4.965 bpc |
| 验证指标 | 3.705 bpc |

这里的 4 层缩小模型只用于验证训练链路和基本收敛趋势，不能与论文 24 层模型的 1.154 bpc 直接比较。

## 常用命令

~~~powershell
# 进入代码目录
cd D:\aft\aft_reproduction

# 运行全部单元测试
python -m unittest discover -s faithful/tests -v

# 查看论文配置
Get-Content faithful\configs.py

# 查看最小实验指标
Get-Content runs_minimal\enwik8_deep_narrow\metrics.jsonl
~~~

运行完整 Enwik8 或 CIFAR-10 前，建议先用 --max-steps 做短测试，再确认 GPU 价格、总时长和总预算。CIFAR-10 的序列长度是 3072，梯度检查点虽然省显存，但会显著降低吞吐；不能仅凭本机 RTX 4050 的结果线性猜测云端费用。

## 云端基准与费用边界

本次 AutoDL RTX 5090 的实际价格为 2.78 元/小时，实例已经关机，最终余额从 10.00 元变为 6.92 元，实际扣费 3.08 元。

完整模型基准使用论文的模型规模、BF16、有效 batch=128 和真实的前向/反向/优化器流程；为了避免把下载速度算入 GPU 速度，基准输入是 synthetic token。结果如下：

| 任务 | 吞吐 | 峰值显存 | 训练 token 外推 |
|---|---:|---:|---:|
| Enwik8，24 层，T=1024 | 21,260.93 token/s | 10.69 GB | 100 epoch 约 117.6 小时，约 327 元 |
| CIFAR-10，24 层，T=3072，checkpointing | 1,162.68 token/s | 3.38 GB | 200 epoch 约 7,339 小时，约 20,403 元 |

因此当前最低成本方案只完成了 Enwik8 缩小模型的真实训练，不会在没有新预算确认的情况下启动论文级全量训练。若以后要追求论文最终数值，优先优化 CIFAR-10 的 kernel、torch.compile 和 micro-batch，而不是直接延长云端运行时间。

## 数据和删除说明

工作区现在只保留继续运行 faithful 实验所需的数据：CIFAR-10 官方压缩包和解压后的 Enwik8。旧实现、旧检查点、重复解压目录、失败下载日志和 PDF 渲染临时文件已经清理。

被清理的旧文件仍存在于 Git 历史中，可以恢复；本次没有改写 Git 历史，也没有删除论文原文、忠实实现、最小实验结果或结果压缩包。

## GitHub 上传说明

根目录的 .gitignore 已经配置好以下规则：

- 忽略 Python 缓存、虚拟环境、IDE 配置和系统临时文件；
- 忽略 CIFAR-10、Enwik8 等本地数据；
- 忽略 best.pt、last.pt、*.pth、*.ckpt 等模型权重；
- 忽略 runs_minimal、metrics.jsonl、日志和本地结果压缩包；
- 保留 .py、.md、.pdf、测试、配置和审计报告。

数据和结果文件原来已经被 Git 跟踪，因此我额外将它们从 Git 索引取消跟踪，但没有删除本地副本。上传前建议执行：

~~~powershell
cd D:\aft
git status
git diff --cached --stat
git add README.md .gitignore aft_reproduction\faithful
git diff --cached --check
~~~

确认变更列表只包含希望上传的内容后，再自行提交和推送：

~~~powershell
git commit -m "clean AFT reproduction layout"
git remote -v
git push origin master
~~~

如果远程仓库使用 main 分支，把最后一条命令中的 master 改成 main。由于本仓库历史中曾经出现过大模型文件，即使当前提交不再包含它们，Git 历史仍可能较大；如果 GitHub 报告历史文件过大，需要另行做 Git 历史清理，不能只靠 .gitignore 解决。
