"""Rebuild tables, plots and a printable report from measurement files only."""

import json
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from .attention import LENGTHS, MODES
from .experiment import fit, read_csv, summarize
from .selector import POLICIES

INK = "#14324b"
TEAL = "#006c68"
COLORS = [INK, "#c45629", "#7d509f", TEAL, "#3979bc"]
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "text.color": INK,
        "axes.prop_cycle": plt.cycler(color=COLORS),
        "pdf.fonttype": 42,
    }
)


def mode(w):
    return f"Local {w}" if int(w) else "Full"


def note(fig, top, text):
    fig.text(0.075, top, textwrap.fill(text, 99), va="top", fontsize=9.6, linespacing=1.5)


def table(fig, top, height, headings, data, widths=None):
    ax = fig.add_axes([0.075, top - height, 0.85, height])
    ax.axis("off")
    t = ax.table(
        cellText=data, colLabels=headings, cellLoc="center", colWidths=widths, bbox=(0, 0, 1, 1)
    )
    t.auto_set_font_size(False)
    t.set_fontsize(8.5)
    for (i, _), cell in t.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(INK if i == 0 else ("#e6f4f3" if i % 2 else "#f2f6fa"))
        if i == 0:
            cell.set_text_props(color="white", weight="bold")


def lines(fig, bottom, costs, field, ylabel):
    ax = fig.add_axes([0.15, bottom, 0.76, 0.23])
    for i, w in enumerate(MODES):
        ax.plot(
            LENGTHS,
            [getattr(c, field) for c in costs if c.window == w],
            marker="os^Dv"[i],
            label=mode(w),
            lw=1.6,
        )
    ax.set_xticks(LENGTHS)
    ax.set(xlabel="Input length (tokens)", ylabel=ylabel)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1), fontsize=8)


def render(root):
    results = root / "Results"
    env = json.loads((results / "environment.json").read_text())
    checks = read_csv(results / "correctness.csv")
    quality = read_csv(results / "quality.csv")
    costs = fit(read_csv(results / "timings.csv"), quality)
    plots = root / "Figures"
    plots.mkdir(exist_ok=True)
    label = {
        "full": "FULL VALIDATION",
        "demo": "SYNTHETIC DEMO / PIPELINE TEST ONLY",
        "quick": "PARTIAL VALIDATION / SMOKE TEST ONLY",
    }[env["mode"]]

    def page(title):
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.075, 0.947, "REAL-TIME SYSTEMS    /    PROJECT 05", color=TEAL, weight="bold")
        fig.text(0.075, 0.897, title, size=20, weight="bold")
        fig.text(0.075, 0.039, label, size=8, weight="bold", color=TEAL)
        fig.text(0.925, 0.039, f"{pdf.get_pagecount()+1:02d}", ha="right")
        return fig

    def save(fig, name):
        pdf.savefig(fig)
        fig.savefig(plots / (name + ".png"), dpi=135)
        plt.close(fig)

    with PdfPages(root / "Report.pdf") as pdf:
        fig = page("Deadline-aware attention on CPU")
        note(
            fig,
            0.865,
            "We compare causal Full attention with four Local windows and use timing, "
            "memory and quality profiles to select a mode for each incoming sequence.",
        )
        info = [
            ["Model", env["model"]],
            ["Validation input", env["dataset"]],
            ["Host", env["cpu"]],
            ["Runtime", f"Linux / Python {env['python']} / {env['ram_gib']} GiB RAM"],
            [
                "Configuration",
                f"CPU / FP32 / batch 1 / {env['threads']} thread setting / no KV cache",
            ],
            ["Input lengths", ",  ".join(map(str, LENGTHS)) + " tokens"],
            ["Attention modes", "Full and blocked Local with W = 64, 128, 256, 512"],
            ["Timing per mode", f"{env['warmup']} warm-ups, {env['repeats']} measured calls"],
        ]
        versions = [f"{k} {v}" for k, v in env["versions"].items()]
        info += [
            ["Libraries", "  /  ".join(versions[i : i + 3])] for i in range(0, len(versions), 3)
        ]
        table(fig, 0.806, 0.29, ["Setting", "Value"], info, [0.26, 0.74])
        note(
            fig,
            0.49,
            "Each block of 64 queries reads only the union of visible keys. A per-row "
            "causal mask removes future keys and those outside the window. The dense masked "
            "reference is used exclusively for correctness checks.",
        )
        rows = []
        tests = [
            ("Full vs original", "Match"),
            ("Blocked vs dense", "Match"),
            ("Large vs Full", "Match"),
            ("Causality", "Unchanged prefix"),
        ]
        for test, expected in tests:
            group = [r for r in checks if r["test"] == test]
            passed = sum(r["passed"] == "True" for r in group)
            rows.append(
                [
                    test,
                    expected,
                    f"{passed}/{len(group)}",
                    f"{max(float(r['max_error']) for r in group):.2e}",
                    f"{np.mean([float(r['mean_error']) for r in group]):.2e}",
                ]
            )
        table(
            fig,
            0.381,
            0.155,
            ["Logit test", "Expected", "Passed", "Max error", "Mean MAE"],
            rows,
            [0.26, 0.23, 0.15, 0.18, 0.18],
        )
        note(
            fig,
            0.197,
            f"{len(checks)} comparisons passed at atol = 1e-4 and rtol = 1e-3. "
            "The last column averages the mean absolute errors of individual tests. Mutating "
            "the second half of a sequence tests whether future tokens influence earlier logits.",
        )
        save(fig, "01-checks")

        fig = page("Quality and eligible windows")
        targets = env["tokens"] - 1
        note(
            fig,
            0.863,
            f"Each setting scores {targets:,} next-token targets. Adjacent chunks share one "
            "boundary token. Perplexity is exp(total negative log-likelihood / target count). "
            "Eligibility allows at most 5% more perplexity than Full at the same length.",
        )
        data = [
            [
                r["length"],
                r["window"],
                f"{float(r['full_ppl']):.4f}",
                f"{float(r['ppl']):.4f}",
                f"{float(r['increase_pct']):+.3f}%",
                "Yes" if r["eligible"] == "True" else "No",
            ]
            for r in quality
            if int(r["window"])
        ]
        table(
            fig,
            0.78,
            0.35,
            ["Length", "Window", "Full PPL", "Local PPL", "Change", "Eligible"],
            data,
        )
        lines(fig, 0.131, costs, "ppl", "Perplexity")
        count = sum(r[-1] == "Yes" for r in data)
        note(fig, 0.085, f"{count} of 16 Local configurations meet the quality requirement.")
        save(fig, "02-quality")

        fig = page("CPU execution costs")
        note(
            fig,
            0.865,
            "A fresh process runs each configuration. Latency covers a complete forward "
            "pass including vocabulary projection. Peak RSS includes model loading, warm-up and "
            "inference. It measures the entire process and can hide small attention savings.",
        )
        data = [
            [c.length, mode(c.window), f"{c.median_ms:.3f}", f"{c.p95_ms:.3f}", f"{c.peak_mib:.2f}"]
            for c in costs
        ]
        table(
            fig, 0.766, 0.535, ["Length", "Mode", "Median (ms)", "P95 (ms)", "Peak RSS (MiB)"], data
        )
        fastest = [
            min((c for c in costs if c.length == n and c.eligible), key=lambda c: c.p95_ms)
            for n in LENGTHS
        ]
        note(
            fig,
            0.195,
            "The lowest eligible P95 at each length was "
            + ", ".join(f"{mode(c.window)} at {c.length}" for c in fastest)
            + ". P95 is an empirical estimate and cannot guarantee a hard deadline.",
        )
        save(fig, "03-costs")

        fig = page("Scaling with sequence length")
        lines(fig, 0.57, costs, "median_ms", "Median latency (ms)")
        lines(fig, 0.205, costs, "peak_mib", "Peak RSS (MiB)")
        full, local = costs[-5], min(costs[-4:], key=lambda c: c.median_ms)
        note(
            fig,
            0.145,
            f"At {full.length} tokens, {mode(local.window)} had the lowest Local median. "
            f"Its latency was {local.median_ms/full.median_ms:.2f} times Full and its peak RSS "
            f"differed by {local.peak_mib-full.peak_mib:+.2f} MiB. Block scheduling and the shared "
            "feed-forward and output layers also contribute to end-to-end costs.",
        )
        save(fig, "04-scaling")
        if (results / "requests.csv").exists():
            requests = read_csv(results / "requests.csv")
            scenario = json.loads((results / "scenario.json").read_text())
            runtime_pages(page, save, scenario, requests)
    print(f"Report written to {root/'Report.pdf'}")


def runtime_pages(page, save, config, requests):
    stats = list(summarize(requests))
    fig = page("Runtime policy comparison")
    note(
        fig,
        0.862,
        f"Full, fixed Local (W={config['fixed']}), length threshold (Local above "
        f"{config['threshold']}) and adaptive selection replay the same {config['requests']} "
        "requests per scenario. Load scales arrival rate relative to Full capacity. The deadline "
        "factor multiplies Full P95 at the request length.",
    )
    data = [
        [
            r["load"],
            r["factor"],
            r["policy"],
            f"{r['miss_pct']:.1f}",
            f"{r['response_ms']:.2f}",
            f"{r['request_ppl']:.3f}",
            f"{r['estimated_peak_mib']:.1f}",
            f"{r['over_budget_pct']:.1f}",
        ]
        for r in stats
    ]
    table(
        fig,
        0.756,
        0.507,
        ["Load", "Factor", "Policy", "Miss %", "Resp. ms", "PPL", "MiB*", "Over %"],
        data,
        [0.09, 0.1, 0.17, 0.12, 0.15, 0.14, 0.12, 0.11],
    )
    note(
        fig,
        0.22,
        "* Mean profiled peak RSS of selected modes. Over % counts projected memory budget "
        "violations. Request PPL uses returned logits. The simulated first-come, first-served queue "
        "adds waiting time to measured service including preparation, selection and switching. "
        "A miss includes any rejection. Budgets alternate between generous and tight.",
    )
    save(fig, "05-policy-table")

    fig = page("Deadline misses and overhead")
    factors = sorted({float(r["factor"]) for r in stats})
    for i, f in enumerate(factors):
        ax = fig.add_axes([0.12 + i * 0.45, 0.60, 0.35, 0.19])
        for p in POLICIES:
            rows = [r for r in stats if r["policy"] == p and float(r["factor"]) == f]
            ax.plot(
                [float(r["load"]) for r in rows], [r["miss_pct"] for r in rows], marker="o", label=p
            )
        ax.set(title=f"Deadline = {f:g} × Full P95", xlabel="Offered load", ylim=(-4, 104))
        if i == 0:
            ax.set_ylabel("Deadline misses (%)")
            fig.legend(
                *ax.get_legend_handles_labels(),
                loc="upper center",
                ncol=4,
                bbox_to_anchor=(0.5, 0.87),
                frameon=False,
            )
        ax.grid(axis="y", alpha=0.2)
    adaptive = [r for r in requests if r["policy"] == "adaptive"]
    forced = sum(r["reason"] == "best_effort" for r in adaptive)
    changes = sum(int(r["switched"]) for r in adaptive)
    note(
        fig,
        0.535,
        f"The adaptive selector switched modes {changes} times in {len(adaptive)} requests. "
        f"It used best effort {forced} times because no eligible option within budget was predicted "
        "to finish by the deadline. Queue buildup reduces the time available for inference.",
    )
    ax = fig.add_axes([0.15, 0.195, 0.76, 0.217])
    for i, metric in enumerate(["decision_ms", "switch_ms", "prep_ms"]):
        means = [np.mean([r[metric] for r in stats if r["policy"] == p]) for p in POLICIES]
        ax.bar(np.arange(4) + (i - 1) * 0.24, np.array(means) * 1000, width=0.24, label=metric[:-3])
    ax.set_xticks(range(4), POLICIES)
    ax.set_ylabel("Mean time per request (µs)")
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1))
    note(
        fig,
        0.148,
        "Switching changes the attention configuration on shared weights without "
        "recompilation. A request that keeps the previous mode contributes zero switching time. "
        "Preparation begins with tokenized input. Offline scoring is outside the service timer.",
    )
    save(fig, "06-deadlines")

    fig = page("Trade-offs across all scenarios")
    fields = [
        ("request_ppl", "Request PPL"),
        ("response_ms", "Response time (ms)"),
        ("estimated_peak_mib", "Mean profiled peak RSS (MiB)"),
        ("miss_pct", "Deadline misses (%)"),
    ]
    for i, (metric, title) in enumerate(fields):
        ax = fig.add_axes([0.119 + (i % 2) * 0.455, 0.585 - (i // 2) * 0.335, 0.36, 0.215])
        values = [np.mean([r[metric] for r in stats if r["policy"] == p]) for p in POLICIES]
        bars = ax.bar(POLICIES, values, color=COLORS[:4])
        ax.bar_label(bars, fmt="%.2f", fontsize=8)
        ax.set_ylim(0, max(1, max(values) * 1.2))
        ax.set_title(title)
        ax.tick_params(axis="x", labelsize=8, rotation=15)
    note(
        fig,
        0.86,
        "Every scenario has equal weight. Lower values are preferable for all four metrics.",
    )

    def miss(policy):
        return np.mean([r["miss_pct"] for r in stats if r["policy"] == policy])

    note(
        fig,
        0.164,
        f"Adaptive selection changed the average miss rate by {miss('adaptive')-miss('full'):+.2f} "
        "percentage points relative to Full. It minimizes validation PPL among eligible modes "
        "that fit the time and memory budgets. Observed request PPL may differ from the "
        "validation estimate. Repeat profiling after changing hardware or thread settings.",
    )
    save(fig, "07-comparison")
