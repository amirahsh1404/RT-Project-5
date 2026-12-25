import unittest
from unittest.mock import patch
import numpy as np

from rt_attention.experiment import replay, summarize, trace
from rt_attention.model import Demo
from rt_attention.selector import Cost, Selector


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.selector = Selector(
            [
                Cost(n, w, p95 / 2, p95, mem, ppl, valid)
                for n in (128, 256, 512, 1024)
                for w, p95, mem, ppl, valid in (
                    (0, 12, 100, 20, True),
                    (64, 1, 50, 23, False),
                    (128, 5, 65, 20.8, True),
                    (256, 7, 75, 20.4, True),
                )
            ]
        )

    def test_quality_memory_and_p95_filters(self):
        for deadline, memory, expected, reason in [
            (12, 100, 0, "feasible"),
            (11, 100, 256, "feasible"),
            (30, 65, 128, "feasible"),
            (-5, 100, 128, "best_effort"),
            (2, 55, None, "memory_rejection"),
        ]:
            choice, status = self.selector.choose("adaptive", 512, deadline, memory)
            self.assertEqual(choice.window if choice else None, expected)
            self.assertEqual(status, reason)

    def test_baselines(self):
        for name, length, expected in [
            ("threshold", 512, 0),
            ("threshold", 1024, 256),
            ("fixed", 128, 256),
            ("full", 1024, 0),
        ]:
            choice, _ = self.selector.choose(name, length, 0, 0)
            self.assertEqual(choice.window, expected)

    def test_shared_trace(self):
        def generate():
            return list(trace(self.selector, 8, 0.9, 0.85, 23))

        self.assertEqual(generate(), generate())
        self.assertEqual(
            sorted(r[1] for r in generate()), [128, 128, 256, 256, 512, 512, 1024, 1024]
        )

    def test_replay_queue_switch_and_rejection(self):
        requests = [(0, 128, 0, 100, 100), (1, 128, 0, 7, 100), (2, 128, 0, 30, 55)]
        tokens = np.arange(512) % Demo.vocab
        with patch(
            "rt_attention.experiment.perf_counter_ns", side_effect=range(0, 100000000, 1000000)
        ):
            rows = list(replay(Demo(), tokens, self.selector, "adaptive", requests))
        self.assertEqual(rows[1]["queue_ms"], rows[0]["service_ms"])
        self.assertEqual(rows[1]["reason"], "best_effort")
        self.assertTrue(rows[1]["switched"])
        self.assertTrue(rows[1]["missed"])
        self.assertTrue(rows[2]["rejected"])
        self.assertEqual(rows[2]["inference_ms"], 0)
        summary = next(summarize([dict(load=1, factor=1, **r) for r in rows]))
        self.assertAlmostEqual(summary["reject_pct"], 100 / 3)
        self.assertGreater(summary["request_ppl"], 1)
