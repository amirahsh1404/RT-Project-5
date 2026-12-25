import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

from rt_attention.attention import LENGTHS, MODES
from rt_attention.experiment import read_csv
from rt_attention.package import bundle, RESULTS, FIGURES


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
            self.assertEqual({p.name for p in data.iterdir()}, set(RESULTS))
            self.assertEqual(len(read_csv(data / "timings.csv")), 60)
            quality = read_csv(data / "quality.csv")
            self.assertEqual(len(quality), 20)
            self.assertTrue(all(int(r["targets"]) == 2048 for r in quality))
            profile = read_csv(data / "profile.csv")
            self.assertEqual(
                [(int(r["length"]), int(r["window"])) for r in profile],
                [(n, w) for n in LENGTHS for w in MODES],
            )
            checks = read_csv(data / "correctness.csv")
            self.assertEqual(len(checks), 47)
            self.assertTrue(all(r["passed"] == "True" for r in checks))
            rules = read_csv(data / "baselines.csv")
            self.assertEqual(len(rules), 24)
            threshold = [int(r["window"]) for r in rules if r["baseline"] == "length_threshold"]
            self.assertEqual(threshold, [0, 0, 0, 256])
            self.assertTrue((root / "Report.pdf").read_bytes().startswith(b"%PDF"))
            self.assertEqual({p.name for p in (root / "Figures").iterdir()}, set(FIGURES))
            self.assertEqual(json.loads((data / "environment.json").read_text())["mode"], "demo")
            (data / "unrelated.csv").touch()
            with ZipFile(bundle(root)) as archive:
                self.assertIsNone(archive.testzip())
                self.assertIn("Code/Project5.ipynb", archive.namelist())
                self.assertIn("Results/baselines.csv", archive.namelist())
                self.assertNotIn("Results/unrelated.csv", archive.namelist())

    def test_incomplete_run_cannot_be_packaged(self):
        with tempfile.TemporaryDirectory() as work:
            with self.assertRaisesRegex(SystemExit, "Missing Phase 1 files"):
                bundle(Path(work))
