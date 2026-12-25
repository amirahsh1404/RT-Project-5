"""Run numerical comparisons before collecting any benchmark data."""

import sys
import numpy as np
from .attention import LENGTHS
from .experiment import write_csv
from .model import Demo, Pythia
from .quality import check


def verify(mode, threads, path, output):
    model = Demo() if mode == "demo" else Pythia(int(threads))
    ids = np.load(path)
    rows = [r for n in LENGTHS for r in check(model, ids[:n])]
    write_csv(output, rows)
    failed = [r for r in rows if not r["passed"]]
    if failed:
        raise SystemExit(f"Numerical checks failed. See {output}: {failed[0]}")
    print(f"Passed {len(rows)} numerical checks.", flush=True)


if __name__ == "__main__":
    verify(*sys.argv[1:])
