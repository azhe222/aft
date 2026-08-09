"""论文配置集中管理：从论文 Section 5.1 / 5.2 逐字转写，避免训练脚本里
出现隐含配置。

两个主配置对应论文两张结果表的最佳（deep/narrow）行：
- CIFAR-10（Table 2 / Section 5.1）：AFT-local-256，L=24，d=256，d'=64，
  T=3072（32x32x3），batch 128，200 epoch，weight decay 0.1；
- Enwik8（Table 4 / Section 5.2）：AFT-local-32，L=24，d=256，d'=256，
  T=1024，batch 128，100 epoch，weight decay 0.5。

论文没有披露 warmup 步数和 CIFAR 首 token 的处理；本项目明确选择
warmup=4000（Vaswani 默认）并在数据侧加入 BOS，这些选择在
REPRODUCTION_AUDIT.md 中有记录。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ExperimentConfig:
    """一份完整实验配置。

    字段说明：
    - task: "cifar10" 或 "enwik8"，决定数据集与 BOS 行为；
    - depth / dim: Transformer 层数 L 与特征维度 d；
    - seq_len: 序列长度 T（CIFAR 是 3072，Enwik8 是 1024）；
    - window_size: AFT-local 的窗口大小 s；
    - position_dim: 位置偏置因子化维度 d'（公式 (7) 的 u/v 宽度）；
    - batch_size: 论文的有效 batch（128）；
    - epochs / learning_rate / weight_decay / dropout: 训练超参；
    - warmup_steps: 线性 warmup 步数（论文未披露，取 Vaswani 默认 4000）；
    - aft_type: "local" / "simple" / "full"，默认 local。
    """

    task: str
    depth: int
    dim: int
    seq_len: int
    window_size: int
    position_dim: int
    batch_size: int
    epochs: int
    learning_rate: float = 3e-3
    weight_decay: float = 0.1
    dropout: float = 0.1
    warmup_steps: int = 4000
    aft_type: str = "local"

    def to_dict(self) -> dict:
        """转成 JSON 友好的 dict，便于写入 config.json。"""
        return asdict(self)


# CIFAR-10 主配置：Table 2 的 AFT-local-256（L=24, d=256）行。
# d'=64、batch=128、200 epoch、wd=0.1、LR=3e-3、dropout=0.1 均来自 Section 5.1。
CIFAR10_DEEP_NARROW = ExperimentConfig(
    task="cifar10",
    depth=24,
    dim=256,
    # 32x32 图像按 HWC 展开为 32*32*3 = 3072 个子像素 token。
    seq_len=32 * 32 * 3,
    window_size=256,
    position_dim=64,
    batch_size=128,
    epochs=200,
    weight_decay=0.1,
)


# Enwik8 主配置：Table 4 的 AFT-local-32（L=24, d=256）行。
# Section 5.2 说明训练协议与 CIFAR 相同，只把 weight decay 提高到 0.5、
# 训练 100 epoch；d'=256 明确写在该节（“window size of 32 and d′=256”）。
ENWIK8_DEEP_NARROW = ExperimentConfig(
    task="enwik8",
    depth=24,
    dim=256,
    seq_len=1024,
    window_size=32,
    position_dim=256,
    batch_size=128,
    epochs=100,
    weight_decay=0.5,
)


PAPER_PRESETS = {
    # 预设名 -> 配置对象；train.py 通过 --preset 选择。
    "cifar10_deep_narrow": CIFAR10_DEEP_NARROW,
    "enwik8_deep_narrow": ENWIK8_DEEP_NARROW,
}


PAPER_TARGETS = {
    # 论文报告的目标指标，用于在日志和 config.json 里对照差异：
    # CIFAR 用 bits/dim（bpd），Enwik8 用 bits per character（bpc）。
    "cifar10_deep_narrow": {"train_bpd": 2.75, "test_bpd": 2.74},
    "enwik8_deep_narrow": {"train_bpc": 0.972, "test_bpc": 1.154},
}
