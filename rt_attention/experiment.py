"""Phase 1 CPU benchmarks and offline baseline comparisons."""

import csv
from dataclasses import dataclass, asdict
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .attention import LENGTHS, MODES


@dataclass(frozen=True)
class Cost:
    length: int
    window: int
    median_ms: float
    p95_ms: float
    peak_mib: float
    ppl: float
    eligible: bool


def write_csv(path, rows):
    iterator = iter(rows)
    first = next(iterator)
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(iterator)


def read_csv(path):
    with Path(path).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def elapsed(start):
    return (perf_counter_ns() - start) / 1e6


def peak_rss_mib():
    # VmHWM belongs to this process image, excluding the pre-exec parent peak.
    with open("/proc/self/status", encoding="ascii") as status:
        for line in status:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    raise RuntimeError("Linux did not provide a process peak RSS")


def benchmark(model, tokens, length, window, repeats, warmup):
    """Run in a fresh Linux process for each configuration, with batch size one."""
    model.switch(window)
    for i in range(-warmup, repeats):
        offset = ((i + warmup) * length) % (len(tokens) - length + 1)
        ids = tokens[offset : offset + length]
        start = perf_counter_ns()
        x = model.prepare(ids)
        prep_ms = elapsed(start)
        start = perf_counter_ns()
        output = model.logits(x)
        latency = elapsed(start)
        del output
        if i >= 0:
            yield dict(
                length=length,
                window=window,
                repeat=i,
                prep_ms=prep_ms,
                inference_ms=latency,
                peak_mib=peak_rss_mib(),
            )


def profile(samples, quality):
    quality_map = {(int(q["length"]), int(q["window"])): q for q in quality}
    costs = []
    for n in LENGTHS:
        for w in MODES:
            q = quality_map[n, w]
            rows = [r for r in samples if int(r["length"]) == n and int(r["window"]) == w]
            times = [float(r["inference_ms"]) for r in rows]
            costs.append(
                Cost(
                    n,
                    w,
                    float(np.median(times)),
                    float(np.percentile(times, 95)),
                    max(float(r["peak_mib"]) for r in rows),
                    float(q["ppl"]),
                    str(q["eligible"]) == "True",
                )
            )
    return costs


def baselines(costs):
    """Reuse the measured configuration at each length for each static rule."""
    for cost in costs:
        name = "full" if cost.window == 0 else f"local_{cost.window}"
        yield dict(baseline=name, **asdict(cost))
        if cost.window == (0 if cost.length <= 512 else 256):
            yield dict(baseline="length_threshold", **asdict(cost))


def worker(file, mode, threads, length, window, repeats, warmup):
    from .model import Demo, Pythia

    model = Demo() if mode == "demo" else Pythia(int(threads))
    rows = benchmark(model, np.load(file), int(length), int(window), int(repeats), int(warmup))
    write_csv(Path(file).with_suffix(".csv"), rows)


if __name__ == "__main__":
    worker(*sys.argv[1:])
