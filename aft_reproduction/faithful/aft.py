"""AFT layers and autoregressive model used by the paper reproduction.

The implementation follows Equations (2), (4), (5), and (7) of
"An Attention Free Transformer" (arXiv:2105.14103v2).  In particular,
AFT-local keeps global connectivity: positions outside the learned local
window have position bias zero (and therefore weight one), not weight zero.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _positive_key(key: Tensor) -> Tensor:
    """Exponentiate keys in fp32 while avoiding infinities in mixed precision."""

    return torch.exp(key.float().clamp(min=-30.0, max=30.0))


def _safe_ratio(numerator: Tensor, denominator: Tensor) -> Tensor:
    eps = torch.finfo(numerator.dtype).eps
    return numerator / denominator.clamp_min(eps)


class AFTSimple(nn.Module):
    """Equation (5), with an optional causal prefix reduction."""

    def __init__(self, dim: int, *, causal: bool) -> None:
        super().__init__()
        self.causal = causal
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.project = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        q, k, v = self.to_q(x), self.to_k(x), self.to_v(x)
        ek = _positive_key(k)
        ekv = ek * v.float()

        if self.causal:
            numerator = ekv.cumsum(dim=1)
            denominator = ek.cumsum(dim=1)
        else:
            numerator = ekv.sum(dim=1, keepdim=True)
            denominator = ek.sum(dim=1, keepdim=True)

        context = _safe_ratio(numerator, denominator)
        y = torch.sigmoid(q.float()) * context
        return self.project(y.to(q.dtype))


class AFTFull(nn.Module):
    """Equation (2) with the factorized position bias from Equation (7)."""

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
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.project = nn.Linear(dim, dim)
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
        bias = self.position_u[:seq_len] @ self.position_v[:seq_len].T
        weights = torch.exp(bias.float().clamp(min=-30.0, max=30.0))
        if self.causal:
            weights = weights.tril()

        numerator = torch.einsum("ts,bsd->btd", weights, ek * v.float())
        denominator = torch.einsum("ts,bsd->btd", weights, ek)
        y = torch.sigmoid(q.float()) * _safe_ratio(numerator, denominator)
        return self.project(y.to(q.dtype))


class AFTLocal(nn.Module):
    """Equation (4) with Equation (7)'s factorized local position bias.

    The implementation avoids a dense T x T matrix.  A global base reduction
    accounts for the zero-bias region, and an ``exp(w) - 1`` correction is
    applied only inside the learned local window.  This is algebraically the
    same decomposition used for AFT-conv in Equation (6).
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
        if window_size < 1:
            raise ValueError("window_size must be positive; use AFTSimple for s=0")
        self.max_seq_len = max_seq_len
        self.window_size = window_size
        self.causal = causal
        self.correction_chunk_size = correction_chunk_size
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.project = nn.Linear(dim, dim)
        self.position_u = nn.Parameter(torch.empty(max_seq_len, position_dim))
        self.position_v = nn.Parameter(torch.empty(max_seq_len, position_dim))
        nn.init.normal_(self.position_u, std=1e-2)
        nn.init.normal_(self.position_v, std=1e-2)

    def _causal_correction(self, values: Tensor, delta: Tensor) -> Tensor:
        # F.pad + unfold produces a strided view [B, T, D, S].  einsum reduces
        # S directly and does not materialize a [B, T, S, D] product tensor.
        pad = self.window_size - 1
        windows = F.pad(values, (0, 0, pad, 0)).unfold(1, self.window_size, 1)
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
        left = (self.window_size - 1) // 2
        right = self.window_size - 1 - left
        windows = F.pad(values, (0, 0, left, right)).unfold(
            1, self.window_size, 1
        )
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
        u = self.position_u[:seq_len]
        v = self.position_v[:seq_len]

        if self.causal:
            pad = self.window_size - 1
            # unfold over dimension zero returns [T, P, S].
            v_windows = F.pad(v, (0, 0, pad, 0)).unfold(
                0, self.window_size, 1
            ).transpose(1, 2)
        else:
            left = (self.window_size - 1) // 2
            right = self.window_size - 1 - left
            v_windows = F.pad(v, (0, 0, left, right)).unfold(
                0, self.window_size, 1
            ).transpose(1, 2)

        bias = torch.einsum("tp,tsp->ts", u, v_windows)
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
            numerator = ekv.cumsum(dim=1) + self._causal_correction(ekv, delta)
            denominator = ek.cumsum(dim=1) + self._causal_correction(ek, delta)
        else:
            numerator = ekv.sum(dim=1, keepdim=True).expand_as(ekv)
            denominator = ek.sum(dim=1, keepdim=True).expand_as(ek)
            numerator = numerator + self._noncausal_correction(ekv, delta)
            denominator = denominator + self._noncausal_correction(ek, delta)

        y = torch.sigmoid(q.float()) * _safe_ratio(numerator, denominator)
        return self.project(y.to(q.dtype))


class FeedForward(nn.Module):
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
    """Pre-LN Transformer block with separate norms and residual paths."""

    def __init__(self, mixer: nn.Module, dim: int, *, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.mixer = mixer
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = FeedForward(dim, multiplier=4, dropout=dropout)
        self.residual_dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.residual_dropout(self.mixer(self.norm1(x)))
        x = x + self.residual_dropout(self.mlp(self.norm2(x)))
        return x


class AFTAutoregressiveModel(nn.Module):
    """Decoder-only AFT used for CIFAR-10 and Enwik8 experiments."""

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
        input_vocab_size = vocab_size + int(use_bos)

        self.token_embedding = nn.Embedding(input_vocab_size, dim)
        self.position_embedding = nn.Parameter(torch.empty(max_seq_len, dim))
        self.embedding_dropout = nn.Dropout(dropout)

        def make_mixer() -> nn.Module:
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

        nn.init.normal_(self.position_embedding, std=0.02)
        self.apply(self._init_transformer_weights)
        # apply() touched the factorized biases; restore the paper's N(0, 1e-2).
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
        _, seq_len = tokens.shape
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"sequence length {seq_len} exceeds max_seq_len={self.max_seq_len}"
            )
        x = self.token_embedding(tokens)
        x = x + self.position_embedding[:seq_len]
        x = self.embedding_dropout(x)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return self.lm_head(self.final_norm(x))

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
