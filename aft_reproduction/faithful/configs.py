"""Configurations transcribed from Sections 5.1 and 5.2 of the paper."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ExperimentConfig:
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
        return asdict(self)


# Best (deep/narrow) CIFAR-10 row in Table 2 and the protocol in Section 5.1.
CIFAR10_DEEP_NARROW = ExperimentConfig(
    task="cifar10",
    depth=24,
    dim=256,
    seq_len=32 * 32 * 3,
    window_size=256,
    position_dim=64,
    batch_size=128,
    epochs=200,
    weight_decay=0.1,
)


# Deep/narrow Enwik8 row in Table 4 and the protocol in Section 5.2.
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
    "cifar10_deep_narrow": CIFAR10_DEEP_NARROW,
    "enwik8_deep_narrow": ENWIK8_DEEP_NARROW,
}


PAPER_TARGETS = {
    "cifar10_deep_narrow": {"train_bpd": 2.75, "test_bpd": 2.74},
    "enwik8_deep_narrow": {"train_bpc": 0.972, "test_bpc": 1.154},
}
