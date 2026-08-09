"""AFT 层与自回归模型，用于复现论文《An Attention Free Transformer》
(arXiv:2105.14103v2)。

本文件按论文公式 (2)、(4)、(5)、(7) 实现 AFT-full、AFT-local、AFT-simple，
以及论文 Section 5.1 的自回归（decoder-only）模型结构。

核心公式：
- Equation (2)（AFT-full）：
    Y_t = sigmoid(Q_t) ⊙ [Σ_{t'} exp(K_{t'} + w_{t,t'}) ⊙ V_{t'}]
                       / [Σ_{t'} exp(K_{t'} + w_{t,t'})]
  其中 w ∈ R^{T×T} 是逐位置对的偏置，⊙ 是逐元素乘。
- Equation (7)：位置偏置因子化为 w_{t,t'} = u_t^T v_{t'}，u, v ∈ R^{T×d'}，
  用 2T·d' 个参数代替 T² 个参数。
- Equation (4)（AFT-local）：只在 |t - t'| < s 的窗口内学习 w，窗口外 w = 0。
  因为 exp(0) = 1，窗口外仍然以权重 1 参与全局求和——这是“全局连接”，
  而不是像稀疏 Transformer 那样把窗口外权重直接置零。
- Equation (5)（AFT-simple）：完全不学位置偏置（等价于 s = 0 的 AFT-local），
  直接对 exp(K) ⊙ V 做全局池化。

数值与因果性约定：
- 所有 exp() 都在 fp32 下计算并 clamp 到 [-30, 30]，避免 BF16/FP16 下溢出为 inf。
- 因果模式只允许 t' ≤ t 的位置参与求和（future masking）。
- AFT-local 的因果窗口自然退化为“当前及过去 s-1 个位置”，
  与论文 |t - t'| < s 在因果遮罩限制下逐元素一致。
- AFT-local 用“全局归约 + exp(w)-1 局部修正”实现，避免构造稠密 T×T 矩阵，
  数学上与公式 (4) 完全等价，这也是 AFT-conv 公式 (6) 使用的同一种分解。
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _positive_key(key: Tensor) -> Tensor:
    """在 fp32 下对 key 做 exp，避免混合精度下出现无穷大。

    论文的 exp(K) 是权重因子，必须恒为正。BF16/FP16 的动态范围很小，
    key 稍大就会溢出为 inf；所以先把 key 转到 fp32、clamp 到 [-30, 30]
    （e^30 ≈ 1.07e13，fp32 完全放得下），再求指数。
    """

    return torch.exp(key.float().clamp(min=-30.0, max=30.0))


def _safe_ratio(numerator: Tensor, denominator: Tensor) -> Tensor:
    """带下界保护的除法，避免分母为 0 时出现 NaN。

    理论上有全局项（至少包含当前/所有位置），分母恒为正；但浮点下取整后
    仍可能得到 0，因此把分母 clamp 到 dtype 的最小正规数 eps 以上。
    """
    eps = torch.finfo(numerator.dtype).eps
    return numerator / denominator.clamp_min(eps)


class AFTSimple(nn.Module):
    """AFT-simple，对应论文公式 (5)。

    Y_t = sigmoid(Q_t) ⊙ [Σ_{t'} exp(K_{t'}) ⊙ V_{t'}] / [Σ_{t'} exp(K_{t'})]

    不学习任何位置偏置，上下文归约退化为元素级全局池化（O(T·d) 复杂度）。
    因果模式下，每个位置只累加 t' ≤ t 的前缀，用 cumsum 一次完成。
    """

    def __init__(self, dim: int, *, causal: bool) -> None:
        super().__init__()
        self.causal = causal
        # 论文把 AFT 设计为 MHA 的“即插即用”替代模块：
        # 输入先经过 Q/K/V 三个线性变换，输出再经过一个线性投影。
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.project = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        # 输入 x: [B, T, dim]（batch, 序列长度, 特征维度）。
        q, k, v = self.to_q(x), self.to_k(x), self.to_v(x)
        # ek = exp(K) 作为非负权重；ekv = exp(K) ⊙ V（逐元素乘）。
        ek = _positive_key(k)
        ekv = ek * v.float()

        if self.causal:
            # 因果模式：分子/分母都只对 t' <= t 的前缀求和，
            # cumsum 沿序列维一次算出所有位置的前缀和，复杂度 O(T·d)。
            numerator = ekv.cumsum(dim=1)
            denominator = ek.cumsum(dim=1)
        else:
            # 非因果模式：所有位置共享同一个全局上下文（keepdim 保留 T 维广播）。
            numerator = ekv.sum(dim=1, keepdim=True)
            denominator = ek.sum(dim=1, keepdim=True)

        # 上下文 = 加权平均的 V；再用 sigmoid(Q) 逐元素门控（论文默认 σq=sigmoid）。
        context = _safe_ratio(numerator, denominator)
        y = torch.sigmoid(q.float()) * context
        return self.project(y.to(q.dtype))


class AFTFull(nn.Module):
    """AFT-full，对应论文公式 (2)，位置偏置采用公式 (7) 的因子化形式。

    这是 AFT 的基本版本：保留完整 T×T 位置偏置矩阵，复杂度 O(T²·d)。
    公式 (7) 把 w 分解为 w = u @ v^T（u, v ∈ R^{T×d'}），
    参数量从 T² 降到 2T·d'，同时论文实验表明还能提升训练/测试表现。
    """

    def __init__(
        self,
        dim: int,
        max_seq_len: int,
        *,
        position_dim: int,
        causal: bool,
    ) -> None:
        super().__init__()
        self.max_seq_len = max_seq_len
        self.causal = causal
        # 与 AFT-simple 相同的 Q/K/V + 输出投影结构。
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.project = nn.Linear(dim, dim)
        # 因子化位置偏置参数：u[t], v[t'] 内积得到 w[t, t']。
        # 论文 Section 5.1 明确 u、v 初始化为 N(0, 1e-2)。
        self.position_u = nn.Parameter(torch.empty(max_seq_len, position_dim))
        self.position_v = nn.Parameter(torch.empty(max_seq_len, position_dim))
        nn.init.normal_(self.position_u, std=1e-2)
        nn.init.normal_(self.position_v, std=1e-2)

    def forward(self, x: Tensor) -> Tensor:
        _, seq_len, _ = x.shape
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"sequence length {seq_len} exceeds max_seq_len={self.max_seq_len}"
            )

        q, k, v = self.to_q(x), self.to_k(x), self.to_v(x)
        ek = _positive_key(k)
        # 构造稠密偏置矩阵 [T, T]：bias[t, t'] = u[t] · v[t']。
        # 只取前 seq_len 行/列，支持短于 max_seq_len 的输入。
        bias = self.position_u[:seq_len] @ self.position_v[:seq_len].T
        # exp(K + w) = exp(K) · exp(w)，所以权重 = exp(w) 与 exp(K) 逐元素乘。
        weights = torch.exp(bias.float().clamp(min=-30.0, max=30.0))
        if self.causal:
            # 因果遮罩：保留下三角（t' <= t），等价于把求和范围限制到前缀。
            weights = weights.tril()

        # einsum "ts,bsd->btd"：对每个目标位置 t 和维度 d，
        # 以权重矩阵第 t 行对所有源位置 t' 求和（分子乘 V，分母不乘）。
        numerator = torch.einsum("ts,bsd->btd", weights, ek * v.float())
        denominator = torch.einsum("ts,bsd->btd", weights, ek)
        y = torch.sigmoid(q.float()) * _safe_ratio(numerator, denominator)
        return self.project(y.to(q.dtype))


class AFTLocal(nn.Module):
    """AFT-local，对应论文公式 (4)，位置偏置用公式 (7) 的因子化形式。

    论文定义：w_{t,t'} 仅在 |t - t'| < s 时学习，其余为 0。
    由于权重 = exp(K + w) = exp(K) · exp(w)，窗口外 w=0 意味着权重因子为 1，
    窗口内的权重因子为 exp(w)。据此把求和拆成两部分：

      Σ_{t'} exp(K+w) ⊙ V
        = Σ_{t'} exp(K) ⊙ V                                （全局基础项，权重 1）
        + Σ_{t'∈窗口} (exp(w)-1) · exp(K) ⊙ V             （局部修正项）

    这个分解避免构造稠密 T×T 矩阵，复杂度 O(T·s·d)；数学上与原公式逐元素
    等价，与 AFT-conv 公式 (6) 使用的分解完全相同。
    """

    def __init__(
        self,
        dim: int,
        max_seq_len: int,
        *,
        window_size: int,
        position_dim: int,
        causal: bool,
        correction_chunk_size: int = 256,
    ) -> None:
        super().__init__()
        # s=0 退化为 AFT-simple，因此 window_size 必须 >= 1。
        if window_size < 1:
            raise ValueError("window_size must be positive; use AFTSimple for s=0")
        self.max_seq_len = max_seq_len
        self.window_size = window_size
        self.causal = causal
        # 局部修正项按序列分块计算，限制峰值内存（长序列时 unfold 视图很大）。
        self.correction_chunk_size = correction_chunk_size
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.project = nn.Linear(dim, dim)
        # 因子化位置偏置参数，初始化同论文 Section 5.1：N(0, 1e-2)。
        self.position_u = nn.Parameter(torch.empty(max_seq_len, position_dim))
        self.position_v = nn.Parameter(torch.empty(max_seq_len, position_dim))
        nn.init.normal_(self.position_u, std=1e-2)
        nn.init.normal_(self.position_v, std=1e-2)

    def _causal_correction(self, values: Tensor, delta: Tensor) -> Tensor:
        """因果模式的局部修正项：每个位置只累加过去 s 个位置。

        values: [B, T, D]（分子传 ekv，分母传 ek）
        delta : [T, S]（第 t 行是目标位置 t 在窗口内的 exp(w)-1 权重，
                        窗口内偏移 0..s-1 对应源位置 t-s+1..t）
        """
        # F.pad + unfold 产生的是步长视图 [B, T, D, S]；einsum 直接归约 S 维，
        # 不会物化出 [B, T, S, D] 的乘积张量，省显存。
        # 在序列维头部补 s-1 个 0，再取长度 s 的滑动窗口：
        # 第 t 个窗口正好覆盖源位置 [t-s+1, t]，与因果 |t-t'| < s 一致。
        pad = self.window_size - 1
        windows = F.pad(values, (0, 0, pad, 0)).unfold(1, self.window_size, 1)
        # 按块做 einsum，避免一次展开 [B, T, S, D] 乘积张量占用过多显存。
        pieces = []
        for start in range(0, values.shape[1], self.correction_chunk_size):
            stop = min(start + self.correction_chunk_size, values.shape[1])
            pieces.append(
                torch.einsum(
                    "btds,ts->btd", windows[:, start:stop], delta[start:stop]
                )
            )
        return torch.cat(pieces, dim=1)

    def _noncausal_correction(self, values: Tensor, delta: Tensor) -> Tensor:
        """非因果模式的局部修正项：以当前位置为中心的 s 长窗口。

        left/right 把窗口在两侧尽量平分（s 为偶数时右侧多一个位置），
        卷积语义与 2D 的 AFT-conv 一致。
        """
        left = (self.window_size - 1) // 2
        right = self.window_size - 1 - left
        windows = F.pad(values, (0, 0, left, right)).unfold(
            1, self.window_size, 1
        )
        # 与 _causal_correction 相同的分块归约。
        pieces = []
        for start in range(0, values.shape[1], self.correction_chunk_size):
            stop = min(start + self.correction_chunk_size, values.shape[1])
            pieces.append(
                torch.einsum(
                    "btds,ts->btd", windows[:, start:stop], delta[start:stop]
                )
            )
        return torch.cat(pieces, dim=1)

    def _position_delta(self, seq_len: int) -> Tensor:
        """计算窗口内的 exp(w)-1 权重矩阵。

        返回 delta: [T, S]（仅因果模式）或 [T, S]（非因果模式为居中窗口），
        其中 delta[t, s] = exp(u[t] · v[t_s]) - 1，t_s 是 t 的第 s 个窗口位置。
        """
        u = self.position_u[:seq_len]
        v = self.position_v[:seq_len]

        if self.causal:
            # 与 _causal_correction 相同的滑动窗口：头部补 pad 后按行 unfold。
            pad = self.window_size - 1
            # unfold over dimension zero returns [T, P, S].
            # 直接对 v（[T, P]）按序列维取窗口，得到 [T, P, S]，
            # 转置成 [T, S, P] 以便和 u[t]（[T, P]）做内积。
            v_windows = F.pad(v, (0, 0, pad, 0)).unfold(
                0, self.window_size, 1
            ).transpose(1, 2)
        else:
            left = (self.window_size - 1) // 2
            right = self.window_size - 1 - left
            v_windows = F.pad(v, (0, 0, left, right)).unfold(
                0, self.window_size, 1
            ).transpose(1, 2)

        # bias[t, s] = u[t] · v[窗口第 s 个位置]，即公式 (7) 的 w。
        bias = torch.einsum("tp,tsp->ts", u, v_windows)
        # expm1(w) = exp(w) - 1：窗口外保持 exp(0)-1 = 0（不加修正），
        # 窗口内则把全局项的权重 1 修正为 exp(w)。
        return torch.expm1(bias.float().clamp(min=-30.0, max=30.0))

    def forward(self, x: Tensor) -> Tensor:
        _, seq_len, _ = x.shape
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"sequence length {seq_len} exceeds max_seq_len={self.max_seq_len}"
            )

        q, k, v = self.to_q(x), self.to_k(x), self.to_v(x)
        ek = _positive_key(k)
        ekv = ek * v.float()
        delta = self._position_delta(seq_len)

        if self.causal:
            # 因果：全局基础项 = 前缀和（cumsum），再叠加上局部修正。
            numerator = ekv.cumsum(dim=1) + self._causal_correction(ekv, delta)
            denominator = ek.cumsum(dim=1) + self._causal_correction(ek, delta)
        else:
            # 非因果：全局基础项对所有位置求和，再叠加居中窗口的局部修正。
            numerator = ekv.sum(dim=1, keepdim=True).expand_as(ekv)
            denominator = ek.sum(dim=1, keepdim=True).expand_as(ek)
            numerator = numerator + self._noncausal_correction(ekv, delta)
            denominator = denominator + self._noncausal_correction(ek, delta)

        # sigmoid(Q) 门控 + 归一化的上下文加权平均，最后投影回原维度。
        y = torch.sigmoid(q.float()) * _safe_ratio(numerator, denominator)
        return self.project(y.to(q.dtype))


class FeedForward(nn.Module):
    """论文 Section 5.1 描述的两层 MLP：Linear -> GELU -> Dropout -> Linear。

    hidden 维度 = dim * multiplier，论文取 multiplier=4。
    """

    def __init__(self, dim: int, *, multiplier: int, dropout: float) -> None:
        super().__init__()
        hidden_dim = dim * multiplier
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class AFTBlock(nn.Module):
    """论文 Section 5.1 的 Transformer block：pre-LN + 独立残差。

    结构：norm1 -> AFT mixer -> 残差连接 -> norm2 -> FFN -> 残差连接。
    - “pre-act/pre-LN”：LayerNorm 在子层之前，而不是之后；
    - 两路子层各有独立的 LayerNorm 和残差，与论文描述一致；
    - dropout 同时用于残差路径和 FFN 内部。
    """

    def __init__(self, mixer: nn.Module, dim: int, *, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.mixer = mixer
        self.norm2 = nn.LayerNorm(dim)
        # 论文固定 4 倍 FFN 宽度。
        self.mlp = FeedForward(dim, multiplier=4, dropout=dropout)
        self.residual_dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        # 残差路径上加 dropout（Transformer 常规做法，论文未逐层指定）。
        x = x + self.residual_dropout(self.mixer(self.norm1(x)))
        x = x + self.residual_dropout(self.mlp(self.norm2(x)))
        return x


class AFTAutoregressiveModel(nn.Module):
    """论文 Section 5.1/5.2 的自回归（decoder-only）AFT 模型。

    CIFAR-10 和 Enwik8 都使用因果 AFT（默认 AFT-local），结构为：
    词嵌入 + 学习位置嵌入 -> 多个 AFTBlock（pre-LN）-> 最终 LayerNorm -> LM head。
    - vocab=256：CIFAR-10 的每个子像素是 0-255 的 256 类，Enwik8 每个字节同理；
    - use_bos=True（CIFAR）时额外有一个 BOS token（id=256）作为序列起始，
      模型因此可以预测全部 3072 个子像素；Enwik8 不使用 BOS；
    - 权重初始化：Linear/Embedding 用 N(0, 0.02)（Transformer 惯例），
      位置偏置 u/v 恢复为论文规定的 N(0, 1e-2)。
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        dim: int,
        depth: int,
        max_seq_len: int,
        aft_type: Literal["local", "simple", "full"] = "local",
        window_size: int = 32,
        position_dim: int = 64,
        dropout: float = 0.1,
        use_bos: bool = False,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.use_bos = use_bos
        self.gradient_checkpointing = gradient_checkpointing
        self.bos_token_id = vocab_size if use_bos else None
        # 有 BOS 时词表额外加 1 个 token（id = vocab_size = 256）。
        input_vocab_size = vocab_size + int(use_bos)

        self.token_embedding = nn.Embedding(input_vocab_size, dim)
        # 学习位置嵌入：论文“adopt learned position embeddings”。
        self.position_embedding = nn.Parameter(torch.empty(max_seq_len, dim))
        self.embedding_dropout = nn.Dropout(dropout)

        def make_mixer() -> nn.Module:
            # 按 aft_type 选择 AFT 变体；自回归模型一律使用因果模式。
            if aft_type == "local":
                return AFTLocal(
                    dim,
                    max_seq_len,
                    window_size=window_size,
                    position_dim=position_dim,
                    causal=True,
                )
            if aft_type == "simple":
                return AFTSimple(dim, causal=True)
            if aft_type == "full":
                return AFTFull(
                    dim,
                    max_seq_len,
                    position_dim=position_dim,
                    causal=True,
                )
            raise ValueError(f"unknown aft_type: {aft_type}")

        self.blocks = nn.ModuleList(
            [AFTBlock(make_mixer(), dim, dropout=dropout) for _ in range(depth)]
        )
        self.final_norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size)

        # Transformer 惯例的初始化：Linear/Embedding 权重 N(0, 0.02)，偏置为 0。
        nn.init.normal_(self.position_embedding, std=0.02)
        self.apply(self._init_transformer_weights)
        # apply() 只处理 Linear/Embedding，不会碰 u/v；
        # 这里显式恢复论文规定的 N(0, 1e-2)（防御性重设）。
        for block in self.blocks:
            mixer = block.mixer
            if hasattr(mixer, "position_u"):
                nn.init.normal_(mixer.position_u, std=1e-2)
                nn.init.normal_(mixer.position_v, std=1e-2)

    @staticmethod
    def _init_transformer_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, tokens: Tensor) -> Tensor:
        # tokens: [B, T] 的长整型 token id。
        _, seq_len = tokens.shape
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"sequence length {seq_len} exceeds max_seq_len={self.max_seq_len}"
            )
        x = self.token_embedding(tokens)
        # 逐位置加上学习的位置嵌入（序列短于 max_seq_len 时只取前 seq_len 行）。
        x = x + self.position_embedding[:seq_len]
        x = self.embedding_dropout(x)
        for block in self.blocks:
            # 梯度检查点：训练时以重算为代价降低激活显存，数学结果不变。
            if self.gradient_checkpointing and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        # 输出 logits [B, T, vocab]（论文用共享的 token 嵌入和预测头，未做权重绑定）。
        return self.lm_head(self.final_norm(x))

    def parameter_count(self) -> int:
        """模型总参数量，用于和论文报告的参数量/规模做核对。"""
        return sum(parameter.numel() for parameter in self.parameters())
