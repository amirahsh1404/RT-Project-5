import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rt_attention.attention import LENGTHS, MODES
from rt_attention.experiment import benchmark, profile
from rt_attention.model import Demo
from rt_attention.quality import quality


class ProfilingTests(unittest.TestCase):
    def test_latency_percentile_and_process_peak(self):
        samples, scores = [], []
        for n in LENGTHS:
            for w in MODES:
                scores.append(dict(length=n, window=w, ppl=42, eligible=True))
                for i in range(1, 21):
                    samples.append(dict(length=n, window=w, inference_ms=i, peak_mib=501 - i))
        for cost in profile(samples, scores):
            self.assertEqual(cost.median_ms, 10.5)
            self.assertAlmostEqual(cost.p95_ms, 19.05)
            self.assertEqual(cost.peak_mib, 500)

    def test_warmups_do_not_enter_raw_samples(self):
        model = Demo()
        with patch.object(model, "logits", wraps=model.logits) as forward:
            rows = list(benchmark(model, np.arange(256) % model.vocab, 128, 64, 3, 2))
        self.assertEqual(forward.call_count, 5)
        self.assertEqual([row["repeat"] for row in rows], [0, 1, 2])
        self.assertTrue(all(row["peak_mib"] > 0 for row in rows))

    def test_resume_reuses_exact_validation_sums(self):
        tokens = np.arange(72) % Demo.vocab
        model = Demo()
        with tempfile.TemporaryDirectory() as work:
            first = quality(model, tokens, 64, Path(work))
            with patch.object(model, "nll", side_effect=AssertionError("Repeated scoring")):
                second = quality(model, tokens, 64, Path(work))
        self.assertEqual(first, second)
