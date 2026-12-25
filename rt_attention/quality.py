"""Test on logits and score each predictable validation position exactly once."""

import math
import numpy as np
from .attention import WINDOWS, MODES

ATOL, RTOL = 1e-4, 1e-3


def check(model, ids):
    inputs = model.prepare(ids)

    def run(window=0, original=False, reference=False, x=inputs):
        model.switch(window, reference, original)
        return np.asarray(model.logits(x))

    def compare(test, w, actual, expected):
        error = np.abs(actual - expected)
        passed = np.allclose(actual, expected, atol=ATOL, rtol=RTOL)
        return dict(
            test=test,
            length=len(ids),
            window=w,
            max_error=float(error.max()),
            mean_error=float(error.mean()),
            passed=bool(passed),
        )

    full = run()
    yield compare("Full vs original", 0, full, run(original=True))
    cut = len(ids) // 2
    changed = ids.copy()
    changed[cut:] = (changed[cut:] + 1) % model.vocab
    other = model.prepare(changed)
    yield compare("Causality", 0, run(x=other)[:cut], full[:cut])
    for w in WINDOWS:
        local = run(w)
        yield compare("Blocked vs dense", w, local, run(w, reference=True))
        if w >= len(ids):
            yield compare("Large vs Full", w, local, full)
        yield compare("Causality", w, run(w, x=other)[:cut], local[:cut])
    if len(ids) > max(WINDOWS):
        yield compare("Large vs Full", len(ids), run(len(ids)), full)


def chunks(tokens, length):
    if length < 2 or len(tokens) < 2:
        raise ValueError("Need at least two tokens")
    for start in range(0, len(tokens) - 1, length - 1):
        yield tokens[start : start + length]


def quality(model, tokens, length, checkpoint=None):
    rows = []
    for w in MODES:
        file = checkpoint / f"{length}-{w}.txt" if checkpoint else None
        if file and file.exists():
            total = float(file.read_text())
        else:
            model.switch(w)
            total = math.fsum(model.nll(x) for x in chunks(tokens, length))
            if not math.isfinite(total):
                raise ValueError(f"Non-finite NLL at N={length} W={w}")
            if file:
                temp = file.with_suffix(".tmp")
                temp.write_text(repr(total))
                temp.replace(file)
        ppl = math.exp(total / (len(tokens) - 1))
        if not w:
            full = ppl
        rows.append(
            dict(
                length=length,
                window=w,
                targets=len(tokens) - 1,
                nll_sum=total,
                ppl=ppl,
                full_ppl=full,
                increase_pct=100 * (ppl / full - 1),
                eligible=ppl <= full * 1.05,
            )
        )
        print(f"N={length} W={w} PPL={ppl:.5f}", flush=True)
    return rows
