"""CPU profiling and controlled single-server replay with real inference calls."""

import csv
import math
import resource
from itertools import groupby
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .attention import LENGTHS, MODES
from .selector import Cost, POLICIES, Selector

LOADS = (0.5, 0.9, 1.2)
DEADLINES = (0.85, 1.5)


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
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            )


def fit(samples, quality):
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


def trace(selector, count, load, deadline, seed):
    """Same arrival times, lengths, deadlines and memory scenarios for each policy."""
    rng = np.random.default_rng(seed)
    mean = np.mean([selector.by_length[n][0].median_ms for n in LENGTHS])
    arrival = 0.0
    lengths = []
    while len(lengths) < count:
        lengths.extend(rng.permutation(LENGTHS))
    for i, length in enumerate(lengths[:count]):
        n = int(length)
        modes = selector.by_length[n]
        rss = [c.peak_mib for c in modes.values() if c.eligible]
        # Tight budget permits at least the lightest eligible configuration.
        budget = float(np.median(rss)) if i % 2 else max(c.peak_mib for c in modes.values()) * 1.1
        yield i, n, arrival, deadline * modes[0].p95_ms, budget
        arrival += float(rng.exponential(mean / load))


def request_nll(output, x):
    """Score the actual returned logits after stopping the service timer."""
    if isinstance(output, np.ndarray):
        logits = output[:-1].astype(float)
        return float(
            (np.logaddexp.reduce(logits, axis=1) - logits[np.arange(len(x) - 1), x[1:]]).sum()
        )
    import torch

    with torch.inference_mode():
        return torch.nn.functional.cross_entropy(output[:-1], x[0, 1:], reduction="sum").item()


def replay(model, tokens, selector, policy, requests):
    """Arrivals use a virtual clock. Measured end-to-end service advances it."""
    available = 0.0
    previous = 0  # evaluate() starts each trace in Full mode
    for i, n, arrival, deadline, budget in requests:
        queue = max(0.0, available - arrival)
        start = perf_counter_ns()
        offset = (i * 997) % (len(tokens) - n + 1)
        x = model.prepare(tokens[offset : offset + n])
        prep = elapsed(start)
        t = perf_counter_ns()
        choice, reason = selector.choose(policy, n, deadline - queue - prep, budget)
        decision = elapsed(t)
        switched = False
        switch = inference = 0.0
        if choice is not None:
            switched = previous != choice.window
            if switched:
                t = perf_counter_ns()
                model.switch(choice.window)
                switch = elapsed(t)
                previous = choice.window
            t = perf_counter_ns()
            output = model.logits(x)
            inference = elapsed(t)
        service = elapsed(start)
        nll = 0.0
        if choice is not None:
            nll = request_nll(output, x)
            del output
        response = queue + service
        available = arrival + response
        yield dict(
            policy=policy,
            request=i,
            length=n,
            arrival_ms=arrival,
            deadline_ms=deadline,
            budget_mib=budget,
            queue_ms=queue,
            prep_ms=prep,
            decision_ms=decision,
            switched=int(switched),
            switch_ms=switch,
            inference_ms=inference,
            service_ms=service,
            response_ms=response,
            reason=reason,
            window=choice.window if choice else -1,
            rejected=int(choice is None),
            missed=int(choice is None or response > deadline),
            estimated_peak_mib=choice.peak_mib if choice else 0.0,
            over_budget=int(choice is not None and choice.peak_mib > budget),
            eligible=int(choice is not None and choice.eligible),
            nll_sum=nll,
            validation_ppl=choice.ppl if choice else None,
        )


def evaluate(model, tokens, costs, args):
    selector = Selector(costs, args.fixed, args.threshold)
    for load in LOADS:
        for factor in DEADLINES:
            requests = list(trace(selector, args.requests, load, factor, args.seed))
            for policy in POLICIES:
                print(f"Load={load} deadline={factor} policy={policy}", flush=True)
                # Warm up on the same shape before each independent replay.
                model.switch(0)
                model.logits(model.prepare(tokens[: max(LENGTHS)]))
                for row in replay(model, tokens, selector, policy, requests):
                    yield dict(load=load, factor=factor, **row)


def summarize(rows):
    def group(r):
        return r["load"], r["factor"], r["policy"]

    for (load, factor, policy), group_rows in groupby(sorted(rows, key=group), group):
        data = list(group_rows)
        completed = [r for r in data if not int(r["rejected"])]
        targets = sum(int(r["length"]) - 1 for r in completed)
        log_sum = sum(float(r["nll_sum"]) for r in completed)

        def mean(field):
            return float(np.mean([float(r[field]) for r in data]))

        yield dict(
            load=load,
            factor=factor,
            policy=policy,
            requests=len(data),
            miss_pct=100 * mean("missed"),
            reject_pct=100 * mean("rejected"),
            over_budget_pct=100 * mean("over_budget"),
            eligible_pct=100 * mean("eligible"),
            response_ms=mean("response_ms"),
            service_ms=mean("service_ms"),
            decision_ms=mean("decision_ms"),
            switch_ms=mean("switch_ms"),
            prep_ms=mean("prep_ms"),
            estimated_peak_mib=mean("estimated_peak_mib"),
            request_ppl=math.exp(log_sum / targets) if targets else float("nan"),
        )
