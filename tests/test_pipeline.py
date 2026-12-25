import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from rt_attention.experiment import read_csv


class PipelineTests(unittest.TestCase):
    def test_isolated_demo_and_report(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MPLCONFIGDIR=str(root / "mpl"))
            subprocess.run(
                [sys.executable, "-m", "rt_attention", "--mode", "demo", "--out", work],
                check=True,
                env=env,
                stdout=subprocess.DEVNULL,
            )
            data = root / "Results"
            self.assertEqual(len(read_csv(data / "timings.csv")), 60)
            self.assertEqual(len(read_csv(data / "quality.csv")), 20)
            self.assertEqual(len(read_csv(data / "profile.csv")), 20)
            self.assertTrue(all(r["passed"] == "True" for r in read_csv(data / "correctness.csv")))
            requests = read_csv(data / "requests.csv")
            self.assertEqual(len(requests), 96)
            self.assertEqual(len(read_csv(data / "strategies.csv")), 24)
            for row in requests:
                if row["policy"] == "adaptive":
                    self.assertEqual(row["over_budget"], "0")
                    self.assertEqual(row["eligible"], "1")
            self.assertTrue((root / "Report.pdf").read_bytes().startswith(b"%PDF"))
            self.assertEqual(len(list((root / "Figures").glob("*.png"))), 7)
            self.assertEqual(json.loads((data / "environment.json").read_text())["mode"], "demo")
