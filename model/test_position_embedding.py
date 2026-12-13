import math
import unittest

import torch

from model.position_embedding import (
    AbsolutePositionalEmbedding,
    RotaryPositionalEmbedding,
    RotaryPostionalEmbedding,
)


class TestPositionEmbedding(unittest.TestCase):
    def test_absolute(self):
        x = torch.zeros(2, 7, 5, dtype=torch.float64)
        pos = AbsolutePositionalEmbedding(5)
        expected = torch.tensor(
            [math.sin(1), math.cos(1), math.sin(10000 ** -0.4),
             math.cos(10000 ** -0.4), math.sin(10000 ** -0.8)], dtype=x.dtype
        )
        torch.testing.assert_close(pos(x)[0, 1], expected)
        time_first = AbsolutePositionalEmbedding(5, seq_dim=0)
        torch.testing.assert_close(time_first(x.transpose(0, 1)), pos(x).transpose(0, 1))
        torch.testing.assert_close(pos(x[:, 3:], offset=3), pos(x)[:, 3:])

    def test_partial_heads(self):
        rope = RotaryPostionalEmbedding(16, 2, 0.5)
        x = torch.randn(2, 2, 7, 8)
        y = rope(x)
        torch.testing.assert_close(y[:, :, 0], x[:, :, 0])
        self.assertTrue(torch.equal(y[..., 4:], x[..., 4:]))
        torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1))
        packed = x.transpose(1, 2).flatten(2)
        torch.testing.assert_close(rope(packed), y.transpose(1, 2).flatten(2))
        time_first = RotaryPositionalEmbedding(16, 2, 0.5, seq_dim=0)
        torch.testing.assert_close(time_first(x.permute(2, 0, 1, 3)), y.permute(2, 0, 1, 3))

    def test_relative_scores_and_cache(self):
        rope = RotaryPositionalEmbedding(8, 2)
        q, k = torch.randn(2, 3, 2, 9, 4, dtype=torch.float64)
        a, b = rope(q, k)
        c, d = rope(q, k, offset=19)
        torch.testing.assert_close(a @ b.mT, c @ d.mT)
        last, all_keys = rope(q[:, :, 6:], k, offset=6, key_offset=0)
        torch.testing.assert_close(last, a[:, :, 6:])
        torch.testing.assert_close(all_keys, b)
        basis = torch.tensor([[1., 0., 1., 0.]])
        expected = torch.tensor([[math.cos(1), math.sin(1), math.cos(.01), math.sin(.01)]])
        torch.testing.assert_close(rope(basis, offset=1), expected)

    def test_precision_and_gradients(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for module in (RotaryPositionalEmbedding(8, 2), AbsolutePositionalEmbedding(8)):
                x = torch.randn(2, 5, 8, dtype=dtype, requires_grad=True)
                y = module(x, offset=8192)
                self.assertEqual(y.dtype, dtype)
                torch.testing.assert_close(y, module(x.float(), offset=8192).to(dtype))
                y.float().sum().backward()
                self.assertTrue(x.grad.isfinite().all())

    def test_invalid_inputs(self):
        for args in [(7, 2), (8, 0), (8, 2, 0.1), (8, 2, 1.2)]:
            with self.assertRaises(ValueError):
                RotaryPositionalEmbedding(*args)
        with self.assertRaises(ValueError):
            AbsolutePositionalEmbedding(4)(torch.zeros(2, 5, 4), offset=-1)


if __name__ == "__main__":
    unittest.main()
