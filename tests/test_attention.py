import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from rt_attention.attention import attention, _attend, BLOCK, WINDOWS
from rt_attention.quality import chunks, check, quality
from rt_attention.model import Demo, Pythia


class AttentionTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def test_partial_blocks_multiple_heads(self):
        for n in (1, 63, 64, 65, 129, 517):
            tensors = self.rng.normal(size=(3, 2, 2, n, 8)).astype("f")
            for w in (1, 17, *WINDOWS):
                with self.subTest(n=n, w=w):
                    with patch("rt_attention.attention._attend", wraps=_attend) as spy:
                        got = attention(*tensors, w)
                        for call in spy.call_args_list:
                            self.assertLessEqual(call.args[0].shape[-2], BLOCK)
                            self.assertLessEqual(call.args[1].shape[-2], BLOCK + w - 1)
                    ref = attention(*tensors, w, reference=True)
                    np.testing.assert_allclose(got, ref, rtol=1e-3, atol=1e-4)
                    if w >= n:
                        np.testing.assert_allclose(got, attention(*tensors), rtol=1e-3, atol=1e-4)

    def test_exact_window_edges(self):
        x = np.arange(132, dtype=float).reshape(1, 1, -1, 1)
        got = attention(0 * x, 0 * x, x, 3).ravel()
        np.testing.assert_allclose(got, [0, 0.5, *range(1, 131)])

    def test_correctness_and_causality(self):
        ids = self.rng.integers(Demo.vocab, size=513)
        self.assertTrue(all(row["passed"] for row in check(Demo(), ids)))

    def test_target_coverage(self):
        for n in (2, 4, 5, 7, 8, 21):
            data = list(range(n))
            targets = [i for part in chunks(data, 4) for i in part[1:]]
            self.assertEqual(targets, data[1:])

    def test_ppl_token_weighting_and_five_percent(self):
        class Fake:
            def switch(self, w):
                self.w = w

            def nll(self, ids):
                ratio = {0: 1, 64: 1.049}.get(self.w, 1.051)
                return sum(np.log(np.array(ids[1:]) * ratio))

        rows = quality(Fake(), [1, 2, 2, 2, 32], 4)
        self.assertAlmostEqual(rows[0]["ppl"], 4)
        self.assertTrue(rows[1]["eligible"])
        self.assertFalse(rows[2]["eligible"])


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
    "requires PyTorch and Transformers",
)
class GPTNeoXTests(unittest.TestCase):
    def test_actual_transformer_no_download(self):
        import torch
        from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

        torch.manual_seed(5)
        config = GPTNeoXConfig(
            vocab_size=51,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=64,
            attn_implementation="eager",
        )
        model = Pythia(1, GPTNeoXForCausalLM(config))
        ids = np.random.default_rng(5).integers(51, size=137)
        for row in check(model, ids):
            self.assertTrue(row["passed"], row)
        x = model.prepare(ids)
        model.switch(0)
        full = model.logits(x)
        model.switch(64)
        local = model.logits(x)
        self.assertFalse(torch.equal(local[64:], full[64:]))
        expected = torch.nn.functional.cross_entropy(local[:-1], x[0, 1:], reduction="sum")
        self.assertAlmostEqual(model.nll(ids), expected.item(), delta=1e-3)
