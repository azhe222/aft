# AFT 论文复现项目

本目录用于复现论文 **An Attention Free Transformer**（AFT，`aft.pdf`）。当前交付包含：

- 与论文公式和因果性对齐的 `faithful/` 实现；
- 真实 Enwik8、CIFAR-10 数据上的端到端训练验证结果（缩小模型）；
- Enwik8 小模型的 AFT 变体/窗口消融和 500 步收敛曲线；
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
    │   ├── REPRODUCTION_AUDIT.md   # 论文规格与差异审计
    │   └── README.md             # 忠实实现使用说明
    ├── runs_minimal/             # 本机真实 Enwik8 最小实验输出
    │   └── enwik8_deep_narrow\
    │       ├── config.json       # 解析后的实验配置
    │       ├── metrics.jsonl     # 训练/验证指标
    │       ├── best.pt           # 最佳检查点
    │       └── last.pt           # 最后检查点
    ├── runs_local/               # 2026-08-09 本机补充实验输出
    │   ├── cifar_smoke\          # CIFAR-10 真实数据冒烟训练
    │   ├── enwik8_simple\        # Enwik8 AFT-simple（s=0）
    │   ├── enwik8_win8\          # Enwik8 AFT-local 窗口 8
    │   ├── enwik8_win32\         # Enwik8 AFT-local 窗口 32
    │   ├── enwik8_win128\        # Enwik8 AFT-local 窗口 128
    │   ├── enwik8_full\          # Enwik8 AFT-full（全窗口）
    │   ├── enwik8_500\           # Enwik8 500 步长训练
    │   ├── probe\                # CIFAR 吞吐探针（仅 3 步，不属实验结果）
    │   └── README.md             # 补充实验结果汇总与复现命令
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

目前已经验证：实现与论文公式一致、数据读取正确、Enwik8 和 CIFAR-10 两条真实数据训练链路都能端到端跑通（含验证与检查点）、AFT 变体/窗口的定性趋势与论文一致。但尚未完成论文规定的 100/200/300 epoch 全量训练，因此**所有小模型指标都不能称为论文最终数值**。本文件汇总了全部实验结果；差异审计见 [faithful/REPRODUCTION_AUDIT.md](aft_reproduction/faithful/REPRODUCTION_AUDIT.md)。

## 如何阅读这个项目

如果你只想确认代码是否能工作，按下面顺序即可：

1. 阅读本文，了解目录和结果边界。
2. 阅读 aft_reproduction/faithful/REPRODUCTION_AUDIT.md，了解论文配置以及旧结果为什么被判为无效。
3. 执行 7 个单元测试，确认公式、因果性和参数形状。
4. 查看 aft_reproduction/runs_minimal/enwik8_deep_narrow/metrics.jsonl 和 aft_reproduction/runs_local/，查看真实数据训练曲线与补充实验。
5. 阅读本文的“本机补充实验”和“云端基准与费用边界”章节，了解本机实验结果、RTX 5090 实测速度和费用估算。

## 主要文件的职责

### 模型实现

- faithful/aft.py：实现 AFT-simple、AFT-full、AFT-local、AFT block 和自回归语言模型。AFT-local 使用“全局基准 + 局部修正”的方式避免构造完整的 T×T 矩阵。
- faithful/vision.py：实现 AFT-conv 二维位置偏置、视觉 block 和 AFT-conv-small。
- faithful/configs.py：集中保存 CIFAR-10、Enwik8 的层数、维度、序列长度、窗口大小、batch、epoch、学习率和论文目标，避免训练脚本中出现隐含配置。

### 数据和训练

- faithful/data.py：CIFAR-10 从官方 tar.gz 直接读取；Enwik8 以 memmap 方式读取；SyntheticAutoregressive 只为 GPU 基准生成形状正确的确定性 token。
- faithful/train.py：语言建模训练入口，负责数据加载、梯度累积、BF16/FP16、AdamW、warmup、验证、日志和检查点；支持 `--aft-type`（local/simple/full）覆盖 AFT 变体做消融。
- faithful/train_imagenet.py：ImageNet-1K 入口，包含 DeiT 风格的 RandAugment、Mixup、CutMix、label smoothing 和 cosine schedule。
- faithful/cloud_benchmark.sh：云端环境检查、单元测试和两个完整模型的短基准脚本。它的 synthetic 模式不产生质量指标。

### 测试和报告

- faithful/tests/test_aft.py：用小张量把实现与论文公式逐项对照，并检查未来 token 不会影响前缀输出。
- faithful/REPRODUCTION_AUDIT.md：记录论文规格、实现选择、已知差异、旧结果失效原因和未完成事项。
- faithful/README.md：面向实际运行的较短使用说明。

## 结果文件怎么读

最小实验目录是 aft_reproduction/runs_minimal/enwik8_deep_narrow/，2026-08-09 的补充实验在 aft_reproduction/runs_local/ 下各子目录（结果汇总见 runs_local/README.md）。每个实验目录的结构相同：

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

## 本机补充实验（2026-08-09，RTX 4050 Laptop 6GB）

在最小实验之外，于本机真实数据上补跑三类实验，产物在 `aft_reproduction/runs_local/`。所有实验都是缩小模型 + 少量优化步，用于验证管线和观察定性趋势，**不代表论文最终数值**。

### CIFAR-10 真实数据冒烟训练（首次端到端验证 CIFAR 管线）

在此之前 CIFAR 只跑过合成基准，这次用官方 `cifar-10-python.tar.gz` 真实数据完整跑通读取 → HWC 子像素展开 → BOS → 增强 → 因果训练 → 验证 → 检查点。目录：`runs_local/cifar_smoke/`。

| 项目 | 数值 |
|---|---:|
| 模型 | AFT-local，2 层，d=64，T=3072，窗口 256，d′=32 |
| 参数量 | 723,008 |
| 训练配置 | micro-batch 1，有效 batch 8，BF16，100 优化步，warmup 50，LR 3e-3 |
| 训练 bpd（累计） | 8.004（10 步）→ 7.197（100 步） |
| 验证 bpd | 6.866（5 个 batch） |
| 耗时 / 吞吐 | 271 秒 / 约 9.0k token/s |
| 峰值显存 | 0.92 GB |

### Enwik8 小模型 AFT 变体/窗口消融（对应论文 Table 5 的思路）

公共配置：4 层，d=128，T=256，d′=64；micro-batch 4，有效 batch 32，100 优化步，warmup 100，LR 3e-3，20 个验证 batch，seed 42。目录：`runs_local/enwik8_{simple,win8,win32,win128,full}/`。

| 变体 | 参数量 | 训练 bpc | 验证 bpc |
|---|---:|---:|---:|
| AFT-simple（s=0） | 891,904 | 4.968 | 3.723 |
| AFT-local，窗口 8 | 1,022,976 | 4.965 | 3.704 |
| AFT-local，窗口 32 | 1,022,976 | 4.965 | 3.705 |
| AFT-local，窗口 128 | 1,022,976 | 4.965 | 3.709 |
| AFT-full（全窗口） | 1,022,976 | 4.965 | 3.710 |

定性结论与论文一致：不学位置偏置（simple）最差；局部偏置带来收益；窗口过大（128/full）没有额外增益。缩小模型 + 100 步下各 local 配置差异仅 0.001–0.005 bpc，处于噪声范围，只能作方向性参考。

### Enwik8 小模型 500 步长训练（收敛曲线）

目录：`runs_local/enwik8_500/`，配置同窗口 32 消融，训练 500 优化步。

| 指标 | 数值 |
|---|---:|
| 训练 bpc（100/200/300/400/500 步） | 4.965 / 4.328 / 3.968 / 3.730 / 3.563 |
| 验证 bpc | 2.698（20 个 batch） |
| 耗时 / 吞吐 | 75 秒 / 约 54.7k token/s |
| 峰值显存 | 0.15 GB |

500 步共接触约 410 万 token，只占 Enwik8 训练集（9000 万字节）的 4.6%，模型仍在持续收敛，距离论文 100 epoch 的结果仍有很大差距。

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

# 复现 AFT 变体/窗口消融（simple / 窗口 8 / 32 / 128 / full）
python -m faithful.train --preset enwik8_deep_narrow `
  --depth 4 --dim 128 --seq-len 256 --aft-type simple --position-dim 64 `
  --epochs 1 --warmup-steps 100 --micro-batch-size 4 --effective-batch-size 32 `
  --amp bf16 --max-steps 100 --eval-max-batches 20 `
  --run-dir runs_local/enwik8_simple

# 复现 Enwik8 500 步长训练
python -m faithful.train --preset enwik8_deep_narrow `
  --depth 4 --dim 128 --seq-len 256 --window-size 32 --position-dim 64 `
  --epochs 1 --warmup-steps 100 --micro-batch-size 4 --effective-batch-size 32 `
  --amp bf16 --max-steps 500 --eval-max-batches 20 `
  --run-dir runs_local/enwik8_500
~~~

运行完整 Enwik8 或 CIFAR-10 前，建议先用 --max-steps 做短测试，再确认 GPU 价格、总时长和总预算。CIFAR-10 的序列长度是 3072，梯度检查点虽然省显存，但会显著降低吞吐；不能仅凭本机 RTX 4050 的结果线性猜测云端费用。

## 云端基准与费用边界

本次 AutoDL RTX 5090 的实际价格为 2.78 元/小时，实例已经关机，最终余额从 10.00 元变为 6.92 元，实际扣费 3.08 元。

完整模型基准使用论文的模型规模、BF16、有效 batch=128 和真实的前向/反向/优化器流程；为了避免把下载速度算入 GPU 速度，基准输入是 synthetic token。结果如下：

| 任务 | 吞吐 | 峰值显存 | 训练 token 外推 |
|---|---:|---:|---:|
| Enwik8，24 层，T=1024 | 21,260.93 token/s | 10.69 GB | 100 epoch 约 117.6 小时，约 327 元 |
| CIFAR-10，24 层，T=3072，checkpointing | 1,162.68 token/s | 3.38 GB | 200 epoch 约 7,339 小时，约 20,403 元 |

因此当前最低成本方案只完成了 Enwik8、CIFAR-10 缩小模型的真实训练验证，不会在没有新预算确认的情况下启动论文级全量训练。若以后要追求论文最终数值，优先优化 CIFAR-10 的 kernel、torch.compile 和 micro-batch，而不是直接延长云端运行时间。

## 数据和删除说明

工作区现在只保留继续运行 faithful 实验所需的数据：CIFAR-10 官方压缩包和解压后的 Enwik8。旧实现、旧检查点、重复解压目录、失败下载日志和 PDF 渲染临时文件已经清理。

被清理的旧文件仍存在于 Git 历史中，可以恢复；本次没有改写 Git 历史，也没有删除论文原文、忠实实现、最小实验结果或结果压缩包。

## GitHub 上传说明

根目录的 .gitignore 已经配置好以下规则：

- 忽略 Python 缓存、虚拟环境、IDE 配置和系统临时文件；
- 忽略 CIFAR-10、Enwik8 等本地数据；
- 忽略 best.pt、last.pt、*.pth、*.ckpt 等模型权重；
- 忽略 runs_minimal、runs_local 等本地运行输出、metrics.jsonl、日志和本地结果压缩包；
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
git push origin main
~~~

本仓库使用 main 分支，直接推送即可。由于旧历史中曾经出现过大模型文件，即使当前提交不再包含它们，Git 历史仍可能较大；如果 GitHub 报告历史文件过大，需要另行做 Git 历史清理，不能只靠 .gitignore 解决。
