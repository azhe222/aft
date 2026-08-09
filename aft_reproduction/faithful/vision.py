"""AFT-conv 与 ImageNet 分类模型，对应论文公式 (6) 和 (8)。

公式 (6)（一维写法，代码实现的是二维版本）：
  Y_t^i = sigmoid(Q_t^i) ⊙
    [conv1d(exp(K^i) ⊙ V^i, exp(w^i)-1) + Σ_{t'} exp(K^i_{t'}) ⊙ V^i_{t'}]
  / [conv1d(exp(K^i), exp(w^i)-1) + Σ_{t'} exp(K^i_{t'})]

要点：
- K 每个 head 只有一个标量通道（[T, h]），Q/V 保留完整 dim（每个 head d/h）；
- 局部卷积核是 exp(w)-1（不是 exp(w)），配合全局求和项后，窗口内权重为
  exp(w)、窗口外权重为 1，因此即使 kernel 很小也保持全局连接；
- 公式 (8) 的位置偏置重参数化：w_i = γ_i·(w_i - mean(w_i))/std(w_i) + β_i，
  γ、β 均为可学习标量且按论文初始化为 0；
- 论文 Section 5.3 的 AFT-conv 模型没有 class token、没有位置嵌入，
  最后一层后做全局平均池化，因此是纯卷积模型，可处理变长/变尺寸输入。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .aft import FeedForward, _positive_key, _safe_ratio


class DropPath(nn.Module):
    """Stochastic Depth（随机深度），DeiT 配方中的正则化。

    以概率 probability 把整条残差路径置零；保留时按 1/(1-p) 放大，
    保证期望输出不变。只在训练时生效，推理时恒等。
    """

    def __init__(self, probability: float) -> None:
        super().__init__()
        self.probability = probability

    def forward(self, x: Tensor) -> Tensor:
        if self.probability == 0.0 or not self.training:
            return x
        keep = 1.0 - self.probability
        # mask 形状为 [B, 1, 1, ...]，对整个样本的所有 token/通道统一置零。
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep)
        return x * mask / keep


class AFTConv2d(nn.Module):
    """二维 AFT-conv，公式 (6) 的 2D 推广，保持全局连接。

    张量形状（batch=B, height=H, width=W, heads=h, head_dim=hd, dim=h*hd）：
    - Q: [B, H, W, h, hd]（保留完整 dim）
    - K: [B, H, W, h]（每个 head 一个标量通道，论文“tie the dimensionality
      of K with #heads”）
    - V: [B, H, W, h, hd]
    - 位置偏置 w: [h, k, k]（每个 head 一张 kernel×kernel 的相对偏置图）

    实现同样使用“全局求和 + exp(w)-1 局部卷积修正”的分解，因此无论 kernel
    多小，每个位置都能看到全图（全局连接），与论文强调的设计一致。
    """

    def __init__(self, dim: int, *, heads: int, kernel_size: int) -> None:
        super().__init__()
        # h 必须整除 dim，否则 head_dim 不是整数；kernel 必须是奇数（中心对称）。
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        if kernel_size % 2 != 1:
            raise ValueError("AFT-conv requires an odd kernel size")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.kernel_size = kernel_size

        # Q/V 保持 dim 维，K 压缩到 heads 维（论文的设计选择，控制参数规模）。
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, heads)
        self.to_v = nn.Linear(dim, dim)
        self.project = nn.Linear(dim, dim)

        # 公式 (8) 的参数：原始偏置 w、逐 head 的增益 γ 和偏移 β。
        # γ、β 初始化为 0 => 重参数化后的偏置恒为 0 => exp(0)-1 = 0，
        # 即训练初期局部修正项为 0，模型从纯全局 AFT-simple 行为开始学习。
        self.position_bias = nn.Parameter(
            torch.empty(heads, kernel_size, kernel_size)
        )
        self.position_gain = nn.Parameter(torch.zeros(heads))
        self.position_offset = nn.Parameter(torch.zeros(heads))
        nn.init.normal_(self.position_bias, std=0.02)

    def reparameterized_bias(self) -> Tensor:
        """公式 (8)：逐 head 对偏置做标准化后，再施加 γ/β 仿射变换。

        每个 head 独立计算 mean/std（对 kernel 内的所有位置），
        std 加上极小下界防止除零。
        """
        flat = self.position_bias.flatten(1)
        mean = flat.mean(dim=1, keepdim=True)
        std = flat.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-5)
        normalized = ((flat - mean) / std).view_as(self.position_bias)
        return (
            self.position_gain[:, None, None] * normalized
            + self.position_offset[:, None, None]
        )

    def forward(self, x: Tensor, height: int, width: int) -> Tensor:
        # 输入 x: [B, T, dim]（T = H*W 的 patch token 序列）。
        batch, tokens, _ = x.shape
        if tokens != height * width:
            raise ValueError("token count must equal height * width")

        # 把序列 reshape 成二维空间网格，便于用 conv2d 做局部归约。
        q = self.to_q(x).view(batch, height, width, self.heads, self.head_dim)
        k = self.to_k(x).view(batch, height, width, self.heads)
        v = self.to_v(x).view(batch, height, width, self.heads, self.head_dim)
        # 转成 conv 友好的排列：
        # Q/V -> [B, h, hd, H, W]，K -> [B, h, H, W]。
        q = q.permute(0, 3, 4, 1, 2)
        k = k.permute(0, 3, 1, 2)
        v = v.permute(0, 3, 4, 1, 2)

        ek = _positive_key(k)
        # ek[:, :, None] 形状 [B, h, 1, H, W]，与 V [B, h, hd, H, W] 广播相乘，
        # 得到 exp(K) ⊙ V（每个 head 的 hd 个通道共享同一个 exp(K) 权重）。
        ekv = ek[:, :, None] * v.float()
        # 局部卷积核 delta = exp(w)-1，形状 [h, k, k]。
        delta = torch.expm1(
            self.reparameterized_bias().float().clamp(min=-30.0, max=30.0)
        )
        padding = self.kernel_size // 2

        # 分子局部项：depth-wise conv2d，每个输出通道使用其所属 head 的 delta。
        # ekv.flatten(1, 2) -> [B, h*hd, H, W]（= dim 个通道）；
        # repeat_interleave 把 [h,k,k] 复制成 [dim,1,k,k]，配合 groups=dim，
        # 使第 c 个通道只用自己的 head 的卷积核。
        value_filters = delta.repeat_interleave(self.head_dim, dim=0)[:, None]
        local_numerator = F.conv2d(
            ekv.flatten(1, 2),
            value_filters,
            padding=padding,
            groups=self.dim,
        ).view(batch, self.heads, self.head_dim, height, width)
        # 分母局部项：K 只有 h 个通道，直接用 delta 作为 [h,1,k,k] 的卷积核，
        # groups=h 让每个 head 独立卷积。
        local_denominator = F.conv2d(
            ek,
            delta[:, None],
            padding=padding,
            groups=self.heads,
        )

        # 全局项：对整个空间求和（keepdim 便于广播），这就是“全局连接”。
        global_numerator = ekv.sum(dim=(-2, -1), keepdim=True)
        global_denominator = ek.sum(dim=(-2, -1), keepdim=True)
        # 总权重 = 全局项（权重 1）+ 局部修正项（exp(w)-1），
        # 等价于窗口内权重 exp(w)、窗口外权重 1。
        numerator = global_numerator + local_numerator
        denominator = global_denominator + local_denominator
        # sigmoid(Q) 门控 + 归一化；denominator 需要扩出 hd 维以匹配 numerator。
        y = torch.sigmoid(q.float()) * _safe_ratio(
            numerator, denominator[:, :, None]
        )
        # 恢复 [B, H, W, h, hd] -> [B, T, dim]，再投影回原维度。
        y = y.permute(0, 3, 4, 1, 2).reshape(batch, tokens, self.dim)
        return self.project(y.to(x.dtype))


class AFTConvBlock(nn.Module):
    """AFT-conv 的 Transformer block：pre-LN + AFT-conv mixer + 4x FFN。

    与自回归模型的 AFTBlock 结构一致，只是 mixer 换成 AFTConv2d，
    并额外使用 stochastic depth（drop_path）。由于 AFT-conv 需要二维网格，
    forward 必须传入当前特征图的高度和宽度。
    """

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
    """论文 Section 5.3 的纯卷积 AFT-conv 图像分类模型。

    - 用 stride=patch_size 的 Conv2d 做 patch embedding（16×16 不重叠 patch）；
    - 与 ViT/DeiT 不同：没有 class token、没有位置嵌入；
    - 最后一层 Transformer block 之后做全局平均池化（GAP），再接分类头；
    - 因此模型是 fully convolutional，可以接受任意（接近）输入尺寸，
      论文用 224 训练后在 384 上直接推理得到更高精度（81.0 -> 81.6）。

    默认配置对应论文 Table 7 的两行：
    - tiny : L=12, d=192, 192 heads, kernel 11x11（top-1 74.8）
    - small: L=12, d=384, 384 heads, kernel 15x15（top-1 81.0，23.0M 参数）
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
        # 输入 [B,3,H,W] -> [B,dim,H/16,W/16]。
        self.patch_embedding = nn.Conv2d(
            3, dim, kernel_size=patch_size, stride=patch_size
        )
        # DeiT 风格的 drop path：深度从 0 线性增加到 drop_path_rate。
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
        # apply() 不会触碰 position_bias（它既不是 Linear 也不是 Conv2d），
        # 这里恢复论文的初始化：γ/β 为 0，原始偏置 N(0, 0.02)。
        for block in self.blocks:
            nn.init.normal_(block.mixer.position_bias, std=0.02)
            nn.init.zeros_(block.mixer.position_gain)
            nn.init.zeros_(block.mixer.position_offset)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        # DeiT 使用的截断正态初始化（std=0.02），偏置初始化为 0。
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv2d):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward_features(self, images: Tensor) -> Tensor:
        # 输入 [B,3,H,W] -> patch 嵌入 [B,dim,H',W']。
        x = self.patch_embedding(images)
        height, width = x.shape[-2:]
        # 展平成 token 序列 [B, H'*W', dim] 供 Transformer block 处理。
        x = x.flatten(2).transpose(1, 2)
        for block in self.blocks:
            x = block(x, height, width)
        # 全局平均池化：对 token 维取均值，得到 [B, dim] 的类别表征。
        return self.final_norm(x).mean(dim=1)

    def forward(self, images: Tensor) -> Tensor:
        # 最终分类 logits [B, num_classes]。
        return self.head(self.forward_features(images))

    def parameter_count(self) -> int:
        """模型总参数量，用于和论文 Table 7 的 23.0M 等数值核对。"""
        return sum(parameter.numel() for parameter in self.parameters())


def aft_conv_tiny(*, heads: int = 192, kernel_size: int = 11) -> AFTConvImageClassifier:
    """Table 7 的 AFT-conv tiny 配置：L=12, d=192（默认 192 heads, kernel 11）。"""
    return AFTConvImageClassifier(dim=192, depth=12, heads=heads, kernel_size=kernel_size)


def aft_conv_small(*, heads: int = 384, kernel_size: int = 15) -> AFTConvImageClassifier:
    """Table 7 的 AFT-conv small 配置：L=12, d=384（默认 384 heads, kernel 15）。"""
    return AFTConvImageClassifier(dim=384, depth=12, heads=heads, kernel_size=kernel_size)
