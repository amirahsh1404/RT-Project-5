"""Profile-based request scheduling. Times in milliseconds, process memory in MiB."""

from dataclasses import dataclass

POLICIES = ("full", "fixed", "threshold", "adaptive")


@dataclass(frozen=True)
class Cost:
    length: int
    window: int
    median_ms: float
    p95_ms: float
    peak_mib: float
    ppl: float
    eligible: bool


class Selector:
    def __init__(self, costs, fixed=256, threshold=512):
        self.by_length = {}
        for cost in costs:
            self.by_length.setdefault(cost.length, {})[cost.window] = cost
        self.fixed = fixed
        self.threshold = threshold

    def choose(self, policy, length, remaining_ms, memory_mib):
        modes = self.by_length[length]
        if policy == "full" or (policy == "threshold" and length <= self.threshold):
            return modes[0], "baseline"
        if policy in ("fixed", "threshold"):
            return modes[self.fixed], "baseline"
        if policy != "adaptive":
            raise ValueError(policy)
        safe = [c for c in modes.values() if c.eligible and c.peak_mib <= memory_mib]
        if not safe:
            return None, "memory_rejection"
        timely = [c for c in safe if c.p95_ms <= remaining_ms]
        if timely:
            return min(timely, key=lambda c: (c.ppl, c.p95_ms, c.peak_mib)), "feasible"
        return min(safe, key=lambda c: (c.p95_ms, c.peak_mib, c.ppl)), "best_effort"
