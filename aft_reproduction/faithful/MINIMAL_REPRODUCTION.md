# AFT 最低成本基本复现实验

日期：2026-08-08

## 结论

最低成本目标已经完成：论文对齐实现通过公式与因果性测试；完整论文模型在 RTX 5090 上完成真实形状的前向、反向、梯度累积和优化器步基准；缩小后的同构 AFT-local 在真实 Enwik8 数据上完成训练、验证和检查点保存。

这是一项工程与训练链路复现，不是论文最终数值复现。没有把缩小模型的指标与论文 24 层、100 epoch 的 1.154 bpc 混为一谈。

## 云端完整模型基准

环境：AutoDL RTX 5090 32GB，PyTorch 2.8.0+cu128，BF16，价格 ¥2.78/小时。基准数据为确定性合成 token，只替代磁盘读取，张量形状、模型、损失、反向传播、梯度累积和优化器步骤保持论文配置。

| 任务 | 完整模型 | 有效 batch | 吞吐 | 峰值显存 | 一个优化步 |
|---|---|---:|---:|---:|---:|
| Enwik8 | 24x256，31.93M 参数，T=1024，local-32 | 128（micro 8 x 16） | 21,260.93 token/s | 10.69 GB | 6.165 s |
| CIFAR-10 | 24x256，29.31M 参数，T=3072，local-256，gradient checkpointing | 128（micro 1 x 128） | 1,162.68 token/s | 3.38 GB | 338.197 s |

云端余额从 ¥10.00 变为 ¥6.92，本次实际费用 ¥3.08。实例 `de474da77f-e08ae808` 已关机，系统盘暂时保留，不再产生 GPU 计费。

按实测吞吐仅外推训练 token（未计验证和 I/O）：

- Enwik8 100 epoch：约 117.6 小时，约 ¥326.9；计入验证建议按 ¥330–350 预算。
- CIFAR-10 200 epoch（保守 checkpointing 路线）：约 7,339 小时，约 ¥20,403，说明当前实现不适合以该路线追求完整数值；必须先优化 kernel、编译和无 checkpointing batch 才有经济意义。

## 本机真实数据基本实验

设备：RTX 4050 Laptop 6GB，PyTorch 2.13.0+cu130，BF16。数据是本地 100,000,000-byte Enwik8 文件的标准训练/验证切片，不是合成数据。

配置：AFT-local-32，4 层，d=128，位置因子维度 64，T=256，1.02M 参数，micro-batch 4，有效 batch 32，100 optimizer steps，warmup 100。

结果：

- 用时 20.795 秒，最终吞吐 39,401.55 token/s；
- 前 10 步累计训练指标 7.708 bpc，100 步累计训练指标 4.965 bpc；
- 20 个验证 batch 的验证指标 3.705 bpc；
- `best.pt`、`last.pt`、`config.json`、`metrics.jsonl` 均已生成并成功重新载入；checkpoint 中 `optimizer_step=100`。

运行命令：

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

## 最低成本边界

本报告足以证明论文公式实现、无未来信息泄漏、完整模型可执行，以及真实数据训练链路能收敛并保存结果。若目标改为复现论文表格中的最终 bpc/bpd，则至少需要完整训练 Enwik8 主配置；那是新的、约 ¥330–350 的预算决策，不属于本次最低成本任务。
