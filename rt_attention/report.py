"""Rebuild tables, plots and a printable report from measurement files only."""

import json
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from .attention import LENGTHS, MODES
from .experiment import baselines, profile, read_csv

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
    costs = profile(read_csv(results / "timings.csv"), quality)
    if not checks or any(row["passed"] != "True" for row in checks):
        raise ValueError("Numerical checks are missing or failed.")
    plots = root / "Figures"
    plots.mkdir(exist_ok=True)
    label = {
        "full": "FULL VALIDATION",
        "demo": "SYNTHETIC DEMO / PIPELINE TEST ONLY",
        "quick": "PARTIAL VALIDATION / SMOKE TEST ONLY",
    }[env["mode"]]

    def page(title):
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(
            0.075,
            0.947,
            "REAL-TIME SYSTEMS    /    PROJECT 05    /    PHASE 1",
            color=TEAL,
            weight="bold",
        )
        fig.text(0.075, 0.897, title, size=20, weight="bold")
        fig.text(0.075, 0.039, label, size=8, weight="bold", color=TEAL)
        fig.text(0.925, 0.039, f"{pdf.get_pagecount()+1:02d}", ha="right")
        return fig

    def save(fig, name):
        pdf.savefig(fig)
        fig.savefig(plots / (name + ".png"), dpi=135)
        plt.close(fig)

    with PdfPages(root / "Report.pdf") as pdf:
        fig = page("Full and Local attention on CPU")
        note(
            fig,
            0.865,
            "We compare Full attention and four fixed Local windows on CPU. For each input length, "
            "we measure latency, peak process memory and next-token prediction quality.",
        )
        info = [
            ["Model", env["model"]],
            ["Validation input", env["dataset"]],
            ["Host", env["cpu"]],
            ["Runtime", f"Linux / Python {env['python']} / {env['ram_gib']} GiB RAM"],
            [
                "Configuration",
                "NumPy / CPU / FP32 / batch 1" if env["mode"] == "demo" else
                f"CPU / FP32 / batch 1 / {env['threads']} threads / no KV cache",
            ],
            ["Input lengths", ",  ".join(map(str, LENGTHS)) + " tokens"],
            ["Full attention", "Implemented and tested / causal"],
            ["Local attention", "Implemented and tested / W = 64, 128, 256, 512"],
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
        lines(fig, 0.14, costs, "ppl", "Perplexity")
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
            + ". P95 describes the slower end of the measured latency distribution.",
        )
        save(fig, "03-costs")

        fig = page("Scaling with sequence length")
        lines(fig, 0.598, costs, "median_ms", "Median latency (ms)")
        lines(fig, 0.265, costs, "peak_mib", "Peak RSS (MiB)")
        threshold = [row for row in baselines(costs) if row["baseline"] == "length_threshold"]
        note(
            fig,
            0.207,
            "The fixed length baseline uses Full up to 512 tokens and Local 256 above "
            "512. The table reuses the measured values at each length.",
        )
        data = [
            [
                r["length"],
                mode(r["window"]),
                f"{r['median_ms']:.3f}",
                f"{r['p95_ms']:.3f}",
                f"{r['peak_mib']:.2f}",
                f"{r['ppl']:.3f}",
            ]
            for r in threshold
        ]
        table(
            fig,
            0.15,
            0.095,
            ["Length", "Mode", "Median (ms)", "P95 (ms)", "RSS (MiB)", "PPL"],
            data,
        )
        save(fig, "04-scaling")
    print(f"Report written to {root/'Report.pdf'}")
