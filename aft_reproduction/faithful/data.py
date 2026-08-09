"""论文对齐的数据集：CIFAR-10 自回归数据、Enwik8 字节级数据、合成基准数据。

- CIFAR-10Autoregressive：把每张 32x32x3 的图按 HWC 顺序展开成 3072 个
  子像素 token（每个 0-255），并实现论文 Section 5.1 的整数空间数据增强：
  随机水平翻转 + 整幅图统一加减 [-10,10] 的亮度偏移 + 裁剪到 [0,255]。
- Enwik8Autoregressive：标准 90M/5M/5M 的 train/validation/test 字节划分
  （沿用 Transformer-XL 的预处理约定），以 memmap 方式读取，不把 100MB
  数据全部读进内存。
- SyntheticAutoregressive：只为 GPU 吞吐/显存基准生成确定性的等长 token，
  形状和自回归移位关系与真实数据一致，但绝不能用于报告模型质量。
"""

from __future__ import annotations

import io
import os
import pickle
import tarfile
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


class CIFAR10Autoregressive(Dataset[tuple[Tensor, Tensor]]):
    """把 CIFAR-10 变成 3072 token 的 HWC 子像素自回归序列。

    直接读取官方 ``cifar-10-python.tar.gz`` 里的 pickle batch 文件，
    不依赖 torchvision 的解压状态，保证复现时数据来源完全确定。
    增强在整数像素空间做（论文原话：add or subtract a value in [-10,10]
    from all its subpixels），先水平翻转，再整图亮度偏移，最后裁剪。
    """

    def __init__(
        self,
        archive: str | os.PathLike[str],
        *,
        train: bool,
        augment: bool,
    ) -> None:
        self.archive = Path(archive)
        self.train = train
        self.augment = augment
        if not self.archive.is_file():
            raise FileNotFoundError(
                f"CIFAR-10 archive not found: {self.archive}. Expected the official "
                "cifar-10-python.tar.gz archive."
            )
        # 一次性读入所有图片（训练 5 个 data_batch，测试 1 个 test_batch）。
        self.images = self._read_archive()

    def _read_archive(self) -> np.ndarray:
        # 官方包内文件名：data_batch_1..5 和 test_batch。
        wanted = (
            [f"data_batch_{index}" for index in range(1, 6)]
            if self.train
            else ["test_batch"]
        )
        batches: list[np.ndarray] = []
        with tarfile.open(self.archive, "r:gz") as tar:
            # 只取普通文件，去掉目录项，便于按 basename 索引。
            members = {
                Path(member.name).name: member
                for member in tar.getmembers()
                if member.isfile()
            }
            for name in wanted:
                if name not in members:
                    raise RuntimeError(f"{name} is missing from {self.archive}")
                stream = tar.extractfile(members[name])
                if stream is None:
                    raise RuntimeError(f"could not read {name} from {self.archive}")
                payload = pickle.load(io.BytesIO(stream.read()), encoding="bytes")
                flat = np.asarray(payload[b"data"], dtype=np.uint8)
                # CIFAR 的 data 是 [N, 3072] 的扁平数组，每行是 CHW。
                batches.append(flat.reshape(-1, 3, 32, 32))
        # 返回形状 [N, 3, 32, 32] 的 uint8 数组。
        return np.concatenate(batches, axis=0)

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        # image: [3, 32, 32]（CHW）。
        image = self.images[index]
        if self.augment:
            # DataLoader 会给每个 worker 独立的 PyTorch RNG；
            # 在这里抽样可以让每个 epoch 都得到新的增强，同时顶层 seed 固定时
            # 整体仍然可复现。
            if torch.rand(()) < 0.5:
                # 随机水平翻转（沿宽度维 W 反转）。
                image = image[:, :, ::-1]
            # 论文的亮度偏移是“整幅图统一加同一个 [-10, 10] 的整数”。
            brightness = int(torch.randint(-10, 11, ()).item())
            # 先转 int16 避免 uint8 溢出，偏移后裁剪回 [0, 255]。
            image = np.clip(image.astype(np.int16) + brightness, 0, 255).astype(
                np.uint8
            )

        # 把 CHW 转成 HWC（论文按 H*W*3 的 RGB 子像素顺序展开序列），
        # 展平后得到 3072 个 token，每个取值 0-255。
        target = torch.from_numpy(np.ascontiguousarray(image.transpose(1, 2, 0))).long()
        target = target.reshape(-1)
        # 论文未说明第一个子像素如何预测；本项目约定加一个独立 BOS token
        # （id=256，词表 0-255 之外），使模型能预测全部 3072 个子像素。
        # 输入 = [BOS] + target[:-1]，目标 = target（标准 next-token 移位）。
        bos = torch.tensor([256], dtype=torch.long)
        inputs = torch.cat((bos, target[:-1]), dim=0)
        return inputs, target


class Enwik8Autoregressive(Dataset[tuple[Tensor, Tensor]]):
    """Enwik8 字符级语言建模数据（论文 Section 5.2）。

    采用标准划分：前 90M 字节训练、5M 验证、5M 测试（Transformer-XL 约定）。
    每个 token 是一个字节（0-255），与 CIFAR-10 一样共享 256 类词表。
    """

    SPLITS = {
        "train": (0, 90_000_000),
        "valid": (90_000_000, 95_000_000),
        "test": (95_000_000, 100_000_000),
    }

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        split: Literal["train", "valid", "test"],
        seq_len: int,
    ) -> None:
        self.path = Path(path)
        self.split = split
        self.seq_len = seq_len
        if not self.path.is_file():
            raise FileNotFoundError(f"Enwik8 byte file not found: {self.path}")
        # 官方 enwik8 解压后恰好是 100,000,000 字节；文件大小不对说明数据损坏。
        if self.path.stat().st_size != 100_000_000:
            raise RuntimeError(
                f"expected a 100,000,000-byte Enwik8 file, got "
                f"{self.path.stat().st_size:,} bytes"
            )
        # memmap 只创建数组视图，不把 100MB 数据复制进内存；
        # offset 直接定位到当前 split 的起始字节。
        start, stop = self.SPLITS[split]
        self.data = np.memmap(
            self.path,
            mode="r",
            dtype=np.uint8,
            offset=start,
            shape=(stop - start,),
        )

    def __len__(self) -> int:
        # 每个样本需要 seq_len+1 个字节（输入 seq_len、目标右移 1 位），
        # 所以样本数是 (N-1) // seq_len。
        return (len(self.data) - 1) // self.seq_len

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        start = index * self.seq_len
        # 复制成独立连续数组：消除 memmap 只读数组的告警，
        # 也让 DataLoader 多 worker 各自持有互不干扰的缓冲区。
        chunk = np.array(
            self.data[start : start + self.seq_len + 1], copy=True, dtype=np.uint8
        )
        values = torch.from_numpy(chunk).long()
        # 输入 = 前 seq_len 字节，目标 = 后移一位的字节（next-byte prediction）。
        return values[:-1], values[1:]


class SyntheticAutoregressive(Dataset[tuple[Tensor, Tensor]]):
    """形状忠实、确定性的合成 token，只用于 GPU 吞吐/显存基准。

    故意绕过真实数据集下载：生成与真实数据同形状、同样“输入是目标右移一位”
    关系的 token，保证前向/反向/优化器路径完全真实，但序列内容没有语义，
    因此只能用来测内存和速度，绝不能用来报告模型质量。
    """

    def __init__(self, *, seq_len: int, samples: int, use_bos: bool) -> None:
        self.seq_len = seq_len
        self.samples = samples
        self.use_bos = use_bos
        self.base = torch.arange(seq_len, dtype=torch.long)

    def __len__(self) -> int:
        return self.samples

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        # 循环取模生成 0-255 的 token；index 不同则内容不同，但形状固定。
        target = (self.base + index + 1).remainder(256)
        if self.use_bos:
            # 镜像 CIFAR 的 BOS 处理（id=256 + 输入右移），形状与真实数据一致。
            inputs = torch.cat((torch.tensor([256]), target[:-1]))
        else:
            # 镜像 Enwik8 的无 BOS 处理。
            inputs = (self.base + index).remainder(256)
        return inputs, target
