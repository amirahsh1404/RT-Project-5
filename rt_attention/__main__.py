"""Reproducible Linux/Colab experiment driver."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import psutil

from .attention import BLOCK, LENGTHS, MODES, WINDOWS
from .experiment import benchmark, evaluate, fit, read_csv, summarize, write_csv
from .model import DATASET, MODEL, REVISION, SPLIT, Demo, Pythia, validation_tokens
from .quality import quality


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", nargs="?", default="all", choices=["all", "phase1", "phase2", "report", "_worker"]
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mode", choices=["full", "quick", "demo"], default="full")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--requests", type=int)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--fixed", type=int, choices=WINDOWS, default=256)
    parser.add_argument("--threshold", type=int, choices=LENGTHS[:-1], default=512)
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.out = args.out or Path("runs") / args.mode
    for name, normal, short in [("repeats", 30, 3), ("warmup", 3, 1), ("requests", 40, 4)]:
        if getattr(args, name) is None:
            setattr(args, name, normal if args.mode == "full" else short)
    if min(args.threads, args.repeats, args.requests, args.warmup) < 1:
        parser.error("threads, repeats, requests and warmup must be positive")
    return args


def make_model(args):
    return Demo() if args.mode == "demo" else Pythia(args.threads)


def environment(args, tokens):
    versions = {}
    for package in (
        "torch",
        "transformers",
        "huggingface-hub",
        "pyarrow",
        "numpy",
        "psutil",
        "matplotlib",
    ):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    cpu = next(
        (
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        platform.machine(),
    )
    return dict(
        mode=args.mode,
        model=MODEL if args.mode != "demo" else "NumPy test fixture",
        dataset=DATASET + "/" + SPLIT if args.mode != "demo" else "synthetic tokens",
        model_revision=REVISION if args.mode != "demo" else None,
        tokens=len(tokens),
        token_sha256=hashlib.sha256(tokens.tobytes()).hexdigest(),
        python=platform.python_version(),
        system=platform.platform(),
        cpu=cpu,
        logical_cpus=os.cpu_count(),
        ram_gib=round(psutil.virtual_memory().total / 2**30, 2),
        versions=versions,
        threads=args.threads,
        seed=args.seed,
        windows=WINDOWS,
        lengths=LENGTHS,
        block=BLOCK,
        repeats=args.repeats,
        warmup=args.warmup,
    )


def worker(args):
    file, n, w = args.worker
    tokens = np.load(file)
    model = make_model(args)
    rows = benchmark(model, tokens, int(n), int(w), args.repeats, args.warmup)
    write_csv(Path(file).with_suffix(".csv"), rows)


def isolate(args, tokens):
    # The driver has not loaded the model. Each exec has its own RSS high-water mark.
    with tempfile.TemporaryDirectory() as work:
        file = Path(work) / "tokens.npy"
        np.save(file, tokens)
        for n in LENGTHS:
            for w in MODES:
                print(f"CPU benchmark N={n} W={w}", flush=True)
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "rt_attention",
                        "_worker",
                        "--mode",
                        args.mode,
                        "--threads",
                        str(args.threads),
                        "--repeats",
                        str(args.repeats),
                        "--warmup",
                        str(args.warmup),
                        "--worker",
                        str(file),
                        str(n),
                        str(w),
                    ],
                    check=True,
                )
                yield from read_csv(file.with_suffix(".csv"))


def run(args):
    if args.stage == "_worker":
        return worker(args)
    root = args.out
    results = root / "Results"
    results.mkdir(exist_ok=True, parents=True)
    metadata = results / "environment.json"
    if args.stage == "report":
        from .report import render

        return render(root)
    if not sys.platform.startswith("linux"):
        raise SystemExit("Use Linux, Colab or the Docker image for Linux Peak RSS units.")
    if args.mode == "demo":
        tokens = np.random.default_rng(args.seed).integers(Demo.vocab, size=2049)
    else:
        tokens = validation_tokens()
        if args.mode == "quick":
            tokens = tokens[:2049]
    env = environment(args, tokens)
    if args.stage in ("all", "phase1"):
        if metadata.exists():
            raise SystemExit("Run directory already contains a profile. Choose a new --out.")
        checkpoint = root / ".progress"
        checkpoint.mkdir(exist_ok=True)
        signature = checkpoint / "run.json"
        identity = json.dumps(env, sort_keys=True)
        if signature.exists() and signature.read_text() != identity:
            raise SystemExit("Cannot resume with different settings. Choose a new --out.")
        signature.write_text(identity)
        # Validate before profiling, in a separate process to avoid carrying model RSS.
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "ids.npy"
            np.save(path, tokens[: max(LENGTHS)])
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "rt_attention.verify",
                    args.mode,
                    str(args.threads),
                    str(path),
                    str(results / "correctness.csv"),
                ],
                check=True,
            )
        if not (results / "timings.csv").exists():
            write_csv(checkpoint / "timings.tmp", isolate(args, tokens))
            (checkpoint / "timings.tmp").replace(results / "timings.csv")
        model = make_model(args)
        scores = (row for n in LENGTHS for row in quality(model, tokens, n, checkpoint))
        write_csv(results / "quality.csv", scores)
        metadata.write_text(json.dumps(env, indent=2))
    else:
        saved = json.loads(metadata.read_text())
        for key in ("mode", "threads", "token_sha256", "cpu", "versions", "model_revision"):
            if env[key] != saved[key]:
                raise SystemExit(f"Phase 1 mismatch in {key}. Use the original environment.")
        model = make_model(args)
    costs = fit(read_csv(results / "timings.csv"), read_csv(results / "quality.csv"))
    write_csv(results / "profile.csv", (asdict(c) for c in costs))
    if args.stage in ("phase2", "all"):
        scenario = dict(
            requests=args.requests, fixed=args.fixed, threshold=args.threshold, seed=args.seed
        )
        (results / "scenario.json").write_text(json.dumps(scenario, indent=2))
        write_csv(results / "requests.csv", evaluate(model, tokens, costs, args))
        write_csv(results / "strategies.csv", summarize(read_csv(results / "requests.csv")))
    from .report import render

    render(root)


if __name__ == "__main__":
    run(parse())
