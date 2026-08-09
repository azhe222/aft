# AFT 论文复现审计与当前状态

审计对象：`aft.pdf`，*An Attention Free Transformer*，arXiv:2105.14103v2。

## 结论

仓库原有的 `evaluation_results*.md`、`EXPERIMENT_REPORT.md` 和旧检查点不能作为论文复现结果。旧自回归模型没有因果遮罩；改变位置 6 之后的输入，会让前 6 个位置的 logits 发生最大 `0.02958` 的变化。旧 CIFAR 脚本还把 torchvision 的 `[0,1]` 数据按 `[-1,1]` 再量化，实际只使用约 `[127,255]`；模型深度、FFN、AFT 变体、位置偏置参数化、优化器、学习率、数据增强和 Enwik8 划分也均未对齐论文。历史报告中 `0.0016 bpd`、`0.0137 bpc` 是未来信息泄漏后的异常指标，应标记为无效而不是优于论文。

新的 `faithful/` 目录与旧代码隔离，旧权重没有被覆盖。当前已经完成“实现复现”、完整论文模型 5090 基准，以及真实 Enwik8 数据的最低成本端到端训练验证；但尚未把 100/200/300 epoch 的论文级训练跑完，因此不能宣称已经复现出论文最终数值。最低成本结果见 `MINIMAL_REPRODUCTION.md`。

## 论文规格

| 实验 | 论文配置 | 论文结果 |
|---|---|---:|
| CIFAR-10 自回归 | AFT-local-256, L=24, d=256, d'=64, T=3072, batch=128, 200 epoch | train 2.75 / test 2.74 bpd |
| Enwik8 | AFT-local-32, L=24, d=256, d'=256, T=1024, batch=128, 100 epoch | train 0.972 / test 1.154 bpc |
| ImageNet-1K | AFT-conv-small, L=12, d=384, 384 heads, kernel=15, crop=224 | 81.0% top-1, 23.0M params |

共同结构为 pre-LN、独立残差、4 倍 FFN。CIFAR/Enwik8 使用因果 AFT；ImageNet 使用非因果 AFT-conv。论文原文与 Apple 页面：

- https://arxiv.org/abs/2105.14103
- https://machinelearning.apple.com/research/attention-free-transformer

## 已实现和验证

- Equation (2)/(4)/(5)/(6)/(7)/(8)：AFT-full、AFT-local、AFT-simple、AFT-conv 及位置偏置参数化。
- AFT-local/AFT-conv 在局部窗口外保持 `w=0`（权重为 1）的全局连接。
- 严格因果前缀：未来 token 扰动测试的前缀输出差异为 0。
- CIFAR HWC 子像素顺序、完整 0-255 量化、BOS、论文的水平翻转 + 整图亮度偏移增强。
- Enwik8 90M/5M/5M 标准 train/validation/test 划分。
- AdamW、Linear 权重衰减分组、warmup + inverse-square-root、梯度累积、BF16/FP16、原子检查点。
- ImageNet DeiT 配方：RandAugment、Mixup、CutMix、random erasing、label smoothing、warmup + cosine；AFT-conv 无 class token/位置嵌入，末层全局平均池化。
- 7 个本地单元测试全部通过：论文公式稠密对照、因果性、参数形状、AFT-conv 公式、论文参数量及合成基准数据的自回归移位；云端上传版本的 6 个核心测试也全部通过。
- CIFAR 官方压缩包 MD5 为 `c58f30108f718f92721af3b95e74349a`；实际读取为 50,000/10,000 张，像素覆盖 0-255。Enwik8 解压文件恰为 100,000,000 bytes。

## 本机 RTX 4050 实测

| 路线 | 配置 | 峰值显存 | 实测吞吐/状态 |
|---|---|---:|---|
| Enwik8 | 完整 24x256, T=1024, micro-batch 1 | 1.76 GB | 786 token/s |
| Enwik8 | 完整模型, micro-batch 3 | 4.41 GB | 热身后约 1,253 token/s |
| CIFAR | 完整 24x256, T=3072, checkpointing | 2.62 GB | 168 token/s，完成前向/反向/优化 |
| CIFAR | 完整模型，不做 checkpointing | >6 GB | OOM；不能在该 4050 上直接跑 |
| ImageNet | AFT-conv-small, batch 1 | 0.23 GB | 完成 224x224 前向/反向 |

本机数据只证明实现可运行，不能直接按理论 TFLOPS 外推云端总成本。AFT-local 的动态局部归约对 kernel、batch、编译器非常敏感，必须在目标 5090 上先跑 20-step 实测。

## RTX 5090 完整模型基准

AutoDL 实例 `de474da77f-e08ae808`：RTX 5090 32GB，PyTorch 2.8.0+cu128，BF16，¥2.78/小时。完整模型以确定性合成 token 排除下载瓶颈，但保留论文张量形状、损失、反向传播、梯度累积和优化器步骤。

| 任务 | 参数量 | 有效 batch | 吞吐 | 峰值显存 | 优化步时间 |
|---|---:|---:|---:|---:|---:|
| Enwik8 24x256, T=1024 | 31.93M | 128 | 21,260.93 token/s | 10.69 GB | 6.165 s |
| CIFAR-10 24x256, T=3072, checkpointing | 29.31M | 128 | 1,162.68 token/s | 3.38 GB | 338.197 s |

余额从 ¥10.00 变为 ¥6.92，本次实付 ¥3.08；实例已关机并停止 GPU 计费。按该吞吐仅计算训练 token，Enwik8 100 epoch 约 117.6 小时/¥326.9；计入验证建议按 ¥330–350。CIFAR checkpointing 路线约 7,339 小时/¥20,403，不具经济性，不能直接启动完整训练。

ImageNet 仍需用户提供有授权的 ImageNet-1K 数据，当前工作区没有该数据。

## 仍需完成才能称为“数值复现”

- 优化 CIFAR kernel、`torch.compile` 和无 checkpointing micro-batch；当前保守路线成本不可接受。
- 至少完整训练 Enwik8 主配置，并从未参与调参的测试集报告 bpc（实测预算约 ¥330–350）。
- 最好运行 3 个随机种子，报告均值、标准差和与论文目标的差值。
- 若要求复现表 7，需补充 ImageNet-1K 授权数据并完成 300 epoch DeiT 配方。

论文没有公开官方训练代码，且未披露 warmup step 数与 CIFAR 首 token 的精确处理。本实现明确采用 warmup=4000 step 和独立 BOS；这些不可消除的实现选择必须随结果一并报告。
