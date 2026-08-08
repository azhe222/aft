"""AFT-conv and ImageNet models following Equations (6) and (8)."""

from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .aft import FeedForward, _positive_key, _safe_ratio


class DropPath(nn.Module):
    def __init__(self, probability: float) -> None:
        super().__init__()
        self.probability = probability

    def forward(self, x: Tensor) -> Tensor:
        if self.probability == 0.0 or not self.training:
            return x
        keep = 1.0 - self.probability
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep)
        return x * mask / keep


class AFTConv2d(nn.Module):
    """Two-dimensional AFT-conv with global connectivity.

    Keys have one channel per head while queries and values retain ``dim``
    channels, as described below Equation (6).  The local filter is applied as
    an ``exp(w) - 1`` correction to a global sum, so every spatial position
    remains connected even when the kernel is small.
    """

    def __init__(self, dim: int, *, heads: int, kernel_size: int) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        if kernel_size % 2 != 1:
            raise ValueError("AFT-conv requires an odd kernel size")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.kernel_size = kernel_size

        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, heads)
        self.to_v = nn.Linear(dim, dim)
        self.project = nn.Linear(dim, dim)

        self.position_bias = nn.Parameter(
            torch.empty(heads, kernel_size, kernel_size)
        )
        self.position_gain = nn.Parameter(torch.zeros(heads))
        self.position_offset = nn.Parameter(torch.zeros(heads))
        nn.init.normal_(self.position_bias, std=0.02)

    def reparameterized_bias(self) -> Tensor:
        flat = self.position_bias.flatten(1)
        mean = flat.mean(dim=1, keepdim=True)
        std = flat.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-5)
        normalized = ((flat - mean) / std).view_as(self.position_bias)
        return (
            self.position_gain[:, None, None] * normalized
            + self.position_offset[:, None, None]
        )

    def forward(self, x: Tensor, height: int, width: int) -> Tensor:
        batch, tokens, _ = x.shape
        if tokens != height * width:
            raise ValueError("token count must equal height * width")

        q = self.to_q(x).view(batch, height, width, self.heads, self.head_dim)
        k = self.to_k(x).view(batch, height, width, self.heads)
        v = self.to_v(x).view(batch, height, width, self.heads, self.head_dim)
        q = q.permute(0, 3, 4, 1, 2)
        k = k.permute(0, 3, 1, 2)
        v = v.permute(0, 3, 4, 1, 2)

        ek = _positive_key(k)
        ekv = ek[:, :, None] * v.float()
        delta = torch.expm1(
            self.reparameterized_bias().float().clamp(min=-30.0, max=30.0)
        )
        padding = self.kernel_size // 2

        value_filters = delta.repeat_interleave(self.head_dim, dim=0)[:, None]
        local_numerator = F.conv2d(
            ekv.flatten(1, 2),
            value_filters,
            padding=padding,
            groups=self.dim,
        ).view(batch, self.heads, self.head_dim, height, width)
        local_denominator = F.conv2d(
            ek,
            delta[:, None],
            padding=padding,
            groups=self.heads,
        )

        global_numerator = ekv.sum(dim=(-2, -1), keepdim=True)
        global_denominator = ek.sum(dim=(-2, -1), keepdim=True)
        numerator = global_numerator + local_numerator
        denominator = global_denominator + local_denominator
        y = torch.sigmoid(q.float()) * _safe_ratio(
            numerator, denominator[:, :, None]
        )
        y = y.permute(0, 3, 4, 1, 2).reshape(batch, tokens, self.dim)
        return self.project(y.to(x.dtype))


class AFTConvBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        *,
        heads: int,
        kernel_size: int,
        dropout: float,
        drop_path: float,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.mixer = AFTConv2d(dim, heads=heads, kernel_size=kernel_size)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = FeedForward(dim, multiplier=4, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.drop_path = DropPath(drop_path)

    def forward(self, x: Tensor, height: int, width: int) -> Tensor:
        x = x + self.drop_path(self.dropout(self.mixer(self.norm1(x), height, width)))
        x = x + self.drop_path(self.dropout(self.mlp(self.norm2(x))))
        return x


class AFTConvImageClassifier(nn.Module):
    """Fully convolutional AFT-conv classifier from Section 5.3.

    Per the paper, this model has no class token and no position embedding;
    global average pooling follows the final Transformer block.
    """

    def __init__(
        self,
        *,
        image_size: int = 224,
        patch_size: int = 16,
        num_classes: int = 1000,
        dim: int = 384,
        depth: int = 12,
        heads: int = 384,
        kernel_size: int = 15,
        dropout: float = 0.0,
        drop_path_rate: float = 0.1,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.patch_embedding = nn.Conv2d(
            3, dim, kernel_size=patch_size, stride=patch_size
        )
        drop_paths = torch.linspace(0, drop_path_rate, depth).tolist()
        self.blocks = nn.ModuleList(
            [
                AFTConvBlock(
                    dim,
                    heads=heads,
                    kernel_size=kernel_size,
                    dropout=dropout,
                    drop_path=drop_paths[index],
                )
                for index in range(depth)
            ]
        )
        self.final_norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        self.apply(self._init_weights)
        for block in self.blocks:
            nn.init.normal_(block.mixer.position_bias, std=0.02)
            nn.init.zeros_(block.mixer.position_gain)
            nn.init.zeros_(block.mixer.position_offset)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv2d):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward_features(self, images: Tensor) -> Tensor:
        x = self.patch_embedding(images)
        height, width = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2)
        for block in self.blocks:
            x = block(x, height, width)
        return self.final_norm(x).mean(dim=1)

    def forward(self, images: Tensor) -> Tensor:
        return self.head(self.forward_features(images))

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def aft_conv_tiny(*, heads: int = 192, kernel_size: int = 11) -> AFTConvImageClassifier:
    return AFTConvImageClassifier(dim=192, depth=12, heads=heads, kernel_size=kernel_size)


def aft_conv_small(*, heads: int = 384, kernel_size: int = 15) -> AFTConvImageClassifier:
    return AFTConvImageClassifier(dim=384, depth=12, heads=heads, kernel_size=kernel_size)
