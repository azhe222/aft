from __future__ import annotations

import unittest

import torch

from faithful.aft import AFTAutoregressiveModel, AFTLocal, AFTSimple
from faithful.data import SyntheticAutoregressive
from faithful.vision import AFTConv2d, aft_conv_small


class AFTEquationTests(unittest.TestCase):
    def test_synthetic_benchmark_data_matches_autoregressive_shapes(self) -> None:
        enwik = SyntheticAutoregressive(seq_len=8, samples=3, use_bos=False)
        inputs, targets = enwik[1]
        self.assertEqual(inputs.shape, (8,))
        self.assertTrue(torch.equal(inputs[1:], targets[:-1]))

        cifar = SyntheticAutoregressive(seq_len=8, samples=3, use_bos=True)
        inputs, targets = cifar[1]
        self.assertEqual(inputs[0].item(), 256)
        self.assertTrue(torch.equal(inputs[1:], targets[:-1]))

    def test_causal_local_matches_dense_equation(self) -> None:
        torch.manual_seed(7)
        layer = AFTLocal(
            dim=5,
            max_seq_len=9,
            window_size=4,
            position_dim=3,
            causal=True,
        ).double()
        x = torch.randn(2, 9, 5, dtype=torch.double)
        actual = layer(x)

        q, k, v = layer.to_q(x), layer.to_k(x), layer.to_v(x)
        bias = layer.position_u @ layer.position_v.T
        positions = torch.arange(9)
        distance = positions[:, None] - positions[None, :]
        local = (distance >= 0) & (distance < layer.window_size)
        causal = distance >= 0
        weights = torch.exp(torch.where(local, bias, torch.zeros_like(bias)))
        weights = weights * causal
        ek = torch.exp(k)
        numerator = torch.einsum("ts,bsd->btd", weights, ek * v)
        denominator = torch.einsum("ts,bsd->btd", weights, ek)
        expected = layer.project(torch.sigmoid(q) * numerator / denominator)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)

    def test_causal_simple_matches_prefix_equation(self) -> None:
        torch.manual_seed(11)
        layer = AFTSimple(dim=4, causal=True).double()
        x = torch.randn(3, 8, 4, dtype=torch.double)
        actual = layer(x)
        q, k, v = layer.to_q(x), layer.to_k(x), layer.to_v(x)
        ek = torch.exp(k)
        expected = layer.project(
            torch.sigmoid(q) * (ek * v).cumsum(1) / ek.cumsum(1)
        )
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)

    def test_autoregressive_model_has_no_future_leakage(self) -> None:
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
        torch.manual_seed(17)
        layer = AFTConv2d(dim=4, heads=2, kernel_size=3).double()
        with torch.no_grad():
            layer.position_gain.copy_(torch.tensor([0.3, -0.2], dtype=torch.double))
            layer.position_offset.copy_(torch.tensor([0.1, 0.05], dtype=torch.double))
        x = torch.randn(1, 9, 4, dtype=torch.double)
        actual = layer(x, 3, 3)

        q = layer.to_q(x).view(1, 3, 3, 2, 2)
        k = layer.to_k(x).view(1, 3, 3, 2)
        v = layer.to_v(x).view(1, 3, 3, 2, 2)
        weights = torch.exp(layer.reparameterized_bias())
        expected_context = torch.empty_like(v)
        for row in range(3):
            for column in range(3):
                for head in range(2):
                    numerator = torch.zeros(2, dtype=torch.double)
                    denominator = torch.tensor(0.0, dtype=torch.double)
                    for source_row in range(3):
                        for source_column in range(3):
                            relative_row = source_row - row + 1
                            relative_column = source_column - column + 1
                            position_weight = torch.tensor(1.0, dtype=torch.double)
                            if 0 <= relative_row < 3 and 0 <= relative_column < 3:
                                position_weight = weights[
                                    head, relative_row, relative_column
                                ]
                            key_weight = torch.exp(
                                k[0, source_row, source_column, head]
                            )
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
        model = aft_conv_small(heads=384, kernel_size=15)
        # Table 7 reports 23.0M; PyTorch's exact bias accounting should round
        # to the same one-decimal-million figure.
        self.assertEqual(round(model.parameter_count() / 1_000_000, 1), 23.0)


if __name__ == "__main__":
    unittest.main()
