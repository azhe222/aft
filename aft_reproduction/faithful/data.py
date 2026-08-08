"""Paper-aligned CIFAR-10 and Enwik8 datasets."""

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
    """CIFAR-10 as a 3072-token HWC sub-pixel sequence.

    The loader reads the standard ``cifar-10-python.tar.gz`` directly, which
    makes the reproduction independent of torchvision extraction state.
    Section 5.1's augmentation is applied in integer pixel space: horizontal
    flip followed by one image-wide integer brightness shift in [-10, 10].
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
        self.images = self._read_archive()

    def _read_archive(self) -> np.ndarray:
        wanted = (
            [f"data_batch_{index}" for index in range(1, 6)]
            if self.train
            else ["test_batch"]
        )
        batches: list[np.ndarray] = []
        with tarfile.open(self.archive, "r:gz") as tar:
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
                batches.append(flat.reshape(-1, 3, 32, 32))
        return np.concatenate(batches, axis=0)

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        image = self.images[index]
        if self.augment:
            # DataLoader seeds the PyTorch RNG independently in each worker.
            # Drawing here gives fresh augmentation every epoch while remaining
            # reproducible when the top-level training seed is fixed.
            if torch.rand(()) < 0.5:
                image = image[:, :, ::-1]
            brightness = int(torch.randint(-10, 11, ()).item())
            image = np.clip(image.astype(np.int16) + brightness, 0, 255).astype(
                np.uint8
            )

        # CIFAR storage is CHW; the paper unrolls each RGB sub-pixel in HWC.
        target = torch.from_numpy(np.ascontiguousarray(image.transpose(1, 2, 0))).long()
        target = target.reshape(-1)
        bos = torch.tensor([256], dtype=torch.long)
        inputs = torch.cat((bos, target[:-1]), dim=0)
        return inputs, target


class Enwik8Autoregressive(Dataset[tuple[Tensor, Tensor]]):
    """The standard 90M/5M/5M Enwik8 byte split used in language modeling."""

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
        if self.path.stat().st_size != 100_000_000:
            raise RuntimeError(
                f"expected a 100,000,000-byte Enwik8 file, got "
                f"{self.path.stat().st_size:,} bytes"
            )
        start, stop = self.SPLITS[split]
        self.data = np.memmap(
            self.path,
            mode="r",
            dtype=np.uint8,
            offset=start,
            shape=(stop - start,),
        )

    def __len__(self) -> int:
        return (len(self.data) - 1) // self.seq_len

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        start = index * self.seq_len
        # Copy removes NumPy's read-only memmap warning and gives each worker an
        # independent, contiguous buffer.
        chunk = np.array(
            self.data[start : start + self.seq_len + 1], copy=True, dtype=np.uint8
        )
        values = torch.from_numpy(chunk).long()
        return values[:-1], values[1:]


class SyntheticAutoregressive(Dataset[tuple[Tensor, Tensor]]):
    """Shape-faithful deterministic tokens for GPU throughput benchmarks.

    This intentionally bypasses dataset downloads.  It is only suitable for
    measuring memory use and training throughput, never model quality.
    """

    def __init__(self, *, seq_len: int, samples: int, use_bos: bool) -> None:
        self.seq_len = seq_len
        self.samples = samples
        self.use_bos = use_bos
        self.base = torch.arange(seq_len, dtype=torch.long)

    def __len__(self) -> int:
        return self.samples

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        target = (self.base + index + 1).remainder(256)
        if self.use_bos:
            inputs = torch.cat((torch.tensor([256]), target[:-1]))
        else:
            inputs = (self.base + index).remainder(256)
        return inputs, target
