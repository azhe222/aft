"""AFT 实现与论文公式的对照测试。

测试思路：对每个 AFT 变体，用“最直接翻译公式”的稠密参考实现（显式构造
T×T 权重矩阵、逐元素循环）与代码里的高效实现做逐元素对比；再用扰动测试
证明自回归模型没有未来信息泄漏。全部用例使用 double 精度和固定随机种子，
保证对比的数值稳定性与可复现性。
"""

from __future__ import annotations

import unittest

import torch

from faithful.aft import AFTAutoregressiveModel, AFTLocal, AFTSimple
from faithful.data import SyntheticAutoregressive
from faithful.vision import AFTConv2d, aft_conv_small


class AFTEquationTests(unittest.TestCase):
    def test_synthetic_benchmark_data_matches_autoregressive_shapes(self) -> None:
        """合成基准数据的形状与自回归移位必须和真实数据一致。

        真实数据里“输入是目标右移一位”；合成数据若破坏了这条关系，
        用它在 GPU 上测出的吞吐/显存就没有代表性。
        """
        enwik = SyntheticAutoregressive(seq_len=8, samples=3, use_bos=False)
        inputs, targets = enwik[1]
        self.assertEqual(inputs.shape, (8,))
        # 无 BOS（Enwik8 风格）：inputs[1:] 必须等于 targets[:-1]。
        self.assertTrue(torch.equal(inputs[1:], targets[:-1]))

        cifar = SyntheticAutoregressive(seq_len=8, samples=3, use_bos=True)
        inputs, targets = cifar[1]
        # 有 BOS（CIFAR 风格）：首 token 必须是 BOS（id=256）。
        self.assertEqual(inputs[0].item(), 256)
        self.assertTrue(torch.equal(inputs[1:], targets[:-1]))

    def test_causal_local_matches_dense_equation(self) -> None:
        """AFT-local（因果、高效分解实现）与公式 (4) 的稠密参考实现逐元素一致。

        参考实现直接构造 [T,T] 权重矩阵：窗口内（0 <= t-t' < s）取
        exp(u·v)，窗口外取 exp(0)=1，再乘因果遮罩。若高效实现（全局归约 +
        exp(w)-1 修正）的分解有任何代数错误，这里会立刻暴露。
        """
        torch.manual_seed(7)
        layer = AFTLocal(
            dim=5,
            max_seq_len=9,
            window_size=4,
            position_dim=3,
            causal=True,
        ).double()
        # 用 double 精度消除 fp32 舍入对“是否逐元素相等”的干扰。
        x = torch.randn(2, 9, 5, dtype=torch.double)
        actual = layer(x)

        q, k, v = layer.to_q(x), layer.to_k(x), layer.to_v(x)
        # 稠密参考：bias[t, t'] = u[t] · v[t']（公式 (7)）。
        bias = layer.position_u @ layer.position_v.T
        positions = torch.arange(9)
        distance = positions[:, None] - positions[None, :]
        # local：因果窗口内（偏移 0..s-1）；causal：t' <= t。
        local = (distance >= 0) & (distance < layer.window_size)
        causal = distance >= 0
        # 窗口外 w=0 => exp(0)=1（全局连接），窗口内 exp(w)。
        weights = torch.exp(torch.where(local, bias, torch.zeros_like(bias)))
        weights = weights * causal
        ek = torch.exp(k)
        # 公式 (2) 的分子/分母，直接对稠密权重做 einsum。
        numerator = torch.einsum("ts,bsd->btd", weights, ek * v)
        denominator = torch.einsum("ts,bsd->btd", weights, ek)
        expected = layer.project(torch.sigmoid(q) * numerator / denominator)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)

    def test_causal_simple_matches_prefix_equation(self) -> None:
        """AFT-simple（因果）与公式 (5) 的前缀和定义一致。"""
        torch.manual_seed(11)
        layer = AFTSimple(dim=4, causal=True).double()
        x = torch.randn(3, 8, 4, dtype=torch.double)
        actual = layer(x)
        q, k, v = layer.to_q(x), layer.to_k(x), layer.to_v(x)
        ek = torch.exp(k)
        # 参考实现：分子/分母都是沿序列维的前缀和（t' <= t）。
        expected = layer.project(
            torch.sigmoid(q) * (ek * v).cumsum(1) / ek.cumsum(1)
        )
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)

    def test_autoregressive_model_has_no_future_leakage(self) -> None:
        """未来 token 不得影响任何前缀位置的输出。

        把位置 7 之后的输入全部换成随机值，前 7 个位置的 logits 必须
        逐位完全不变（atol=0）。这是对“因果 AFT 没有信息泄漏”的直接验证；
        仓库旧实现正是因为没有因果遮罩而在此测试上失败。
        """
        torch.manual_seed(13)
        model = AFTAutoregressiveModel(
            vocab_size=256,
            dim=16,
            depth=2,
            max_seq_len=12,
            aft_type="local",
            window_size=4,
            position_dim=5,
            dropout=0.0,
        ).eval()
        original = torch.randint(0, 256, (2, 12))
        changed = original.clone()
        changed[:, 7:] = torch.randint(0, 256, changed[:, 7:].shape)
        with torch.no_grad():
            before = model(original)
            after = model(changed)
        torch.testing.assert_close(before[:, :7], after[:, :7], rtol=0, atol=0)

    def test_position_factorization_has_paper_shape(self) -> None:
        """公式 (7) 的因子化参数量：2·T·d'。

        以 CIFAR 配置（T=3072, d'=64）验证位置偏置参数正好是 2*3072*64，
        而不是稠密矩阵的 T²。
        """
        layer = AFTLocal(
            dim=256,
            max_seq_len=3072,
            window_size=256,
            position_dim=64,
            causal=True,
        )
        position_parameters = layer.position_u.numel() + layer.position_v.numel()
        self.assertEqual(position_parameters, 2 * 3072 * 64)

    def test_aft_conv_matches_equation_six(self) -> None:
        """二维 AFT-conv 与公式 (6) 的逐位置参考实现逐元素一致。

        参考实现对每个 (row, column, head) 显式遍历全部源位置：窗口内位置
        权重取 exp(w)（重参数化后的偏置），窗口外权重取 1（全局连接）。
        这同时验证了公式 (8) 的重参数化和 conv2d 的 groups 分组实现。
        """
        torch.manual_seed(17)
        layer = AFTConv2d(dim=4, heads=2, kernel_size=3).double()
        with torch.no_grad():
            # 给 γ/β 设非零值，确保测试覆盖完整的重参数化路径（而不只是初始 0）。
            layer.position_gain.copy_(torch.tensor([0.3, -0.2], dtype=torch.double))
            layer.position_offset.copy_(torch.tensor([0.1, 0.05], dtype=torch.double))
        x = torch.randn(1, 9, 4, dtype=torch.double)
        actual = layer(x, 3, 3)

        # 与实现相同的方式重排张量：Q/V -> [B,H,W,h,hd]，K -> [B,H,W,h]。
        q = layer.to_q(x).view(1, 3, 3, 2, 2)
        k = layer.to_k(x).view(1, 3, 3, 2)
        v = layer.to_v(x).view(1, 3, 3, 2, 2)
        # 权重 = exp(重参数化偏置)；窗口外则为 1。
        weights = torch.exp(layer.reparameterized_bias())
        expected_context = torch.empty_like(v)
        # 三重循环：目标位置 (row, column) x head；对每个源位置累加。
        for row in range(3):
            for column in range(3):
                for head in range(2):
                    numerator = torch.zeros(2, dtype=torch.double)
                    denominator = torch.tensor(0.0, dtype=torch.double)
                    for source_row in range(3):
                        for source_column in range(3):
                            # kernel=3 时相对偏移范围是 [-1, 1]。
                            relative_row = source_row - row + 1
                            relative_column = source_column - column + 1
                            position_weight = torch.tensor(1.0, dtype=torch.double)
                            # 源位置落在窗口内 => 权重 exp(w)；否则为 1。
                            if 0 <= relative_row < 3 and 0 <= relative_column < 3:
                                position_weight = weights[
                                    head, relative_row, relative_column
                                ]
                            key_weight = torch.exp(
                                k[0, source_row, source_column, head]
                            )
                            # 总权重 = 位置权重 * exp(K)（公式 (6) 的 exp(K+w)）。
                            combined = position_weight * key_weight
                            numerator += combined * v[
                                0, source_row, source_column, head
                            ]
                            denominator += combined
                    expected_context[0, row, column, head] = numerator / denominator
        expected = torch.sigmoid(q) * expected_context
        expected = layer.project(expected.reshape(1, 9, 4))
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)

    def test_aft_conv_small_matches_paper_parameter_scale(self) -> None:
        """AFT-conv-small 参数量与论文 Table 7 的 23.0M 一致。"""
        model = aft_conv_small(heads=384, kernel_size=15)
        # 论文报告 23.0M；PyTorch 对偏置的精确计数取一位小数后应等于该值。
        self.assertEqual(round(model.parameter_count() / 1_000_000, 1), 23.0)


if __name__ == "__main__":
    unittest.main()
