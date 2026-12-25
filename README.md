# Deadline-aware attention on CPU

Real-Time Systems · Project 5

This project runs Pythia-70m on WikiText-2 and measures how attention windows affect latency, memory and prediction quality. A runtime selector uses the measurements to choose Full or Local attention for each request. A single-server simulator compares it with three baselines on identical request traces.

## **How to run**

**For the complete experiment, run both phases in [Project5.ipynb](Project5.ipynb) on a Google Colab CPU runtime, or follow the Linux commands below.** The first run downloads the public model and validation split from Hugging Face. No GPU or training is required.

### Google Colab

1. Open [Colab](https://colab.research.google.com/), upload `Project5.ipynb` and select a CPU runtime.
2. Run the setup cell. It uses a local checkout, a source ZIP uploaded to the Colab Files panel, or the GitHub repository. For a private or unpublished repository, run `git archive -o Project5-source.zip HEAD` locally and upload that ZIP first.
3. Keep `MODE = "full"` for the course results. Run the remaining cells in order. Download the ZIP from the last cell before disconnecting.

### Linux terminal

Use Python 3.11 or 3.12. Run these commands from the directory containing `rt_attention/`. In an extracted submission this is `Code/`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -r requirements.txt
python -m unittest discover -v
```

**Run the full experiment and build the submission ZIP**

```bash
python -m rt_attention
python -m rt_attention.package runs/full
```

**Open `runs/full/Report.pdf` for the results.** The bundle at `runs/full/Project5-full.zip` contains the report, figures, CSVs, settings, README, notebook, code and tests. Add your group details before submitting.

| Command | Purpose |
| --- | --- |
| `python -m rt_attention --mode quick` | Check real weights and 2,049 validation tokens with short timings |
| `OPENBLAS_NUM_THREADS=1 python -m rt_attention --mode demo` | Exercise the pipeline without downloads using a tiny synthetic NumPy fixture |
| `python -m rt_attention phase1 --out runs/trial` | Check correctness, measure CPU costs and PPL, and produce the Phase 1 report |
| `python -m rt_attention phase2 --out runs/trial` | Reuse that profile for runtime evaluation and extend the report |
| `python -m rt_attention report --out runs/trial` | Rebuild figures and PDF from saved measurements |
| `python -m rt_attention --help` | Show all parameters |

Only `full` scores the entire validation split. The `quick` and `demo` reports are marked as test runs. The demo and report generator need only NumPy, Matplotlib and psutil. The GPT-NeoX test is skipped if its dependencies are missing.

Full CPU validation can take hours. Rerun an interrupted Phase 1 command with the same code, settings and output path to reuse completed timings and per-configuration NLL checkpoints. Use a fresh `--out` for a new experiment. For a completed Phase 1 run, use `phase2` with the same mode, CPU and thread count. Rerunning Phase 2 replaces that directory's replay results. Keep outputs on persistent storage when using a temporary runtime.

### Docker

```bash
docker build -t rt5-cpu .
docker run --rm rt5-cpu
docker run --rm -v "$PWD/runs:/work/runs" -v rt5-hf:/root/.cache/huggingface rt5-cpu python -m rt_attention
```

The first container runs the test suite. The second runs the full experiment and saves results on the host.

## Method

### Phase 1 · Profiling

- The [Pythia-70m checkpoint](https://huggingface.co/EleutherAI/pythia-70m) is pinned in `model.py`. The runner uses FP32, batch size one, evaluation mode, unpadded sequences and no key/value cache. The [GPT-NeoX attention interface](https://github.com/huggingface/transformers/blob/v4.55.4/src/transformers/models/gpt_neox/modeling_gpt_neox.py) receives the projected queries, keys and values after rotary embeddings.
- Input lengths are 128, 256, 512 and 1,024. Full attends to all available past and current tokens. Local windows contain 64, 128, 256 or 512 tokens, including the current position. Each block of 64 queries reads at most `W + 63` keys. The dense local mask is a correctness oracle only.
- Each run checks Full against the original eager model, blocked Local against dense Local, large windows against Full, and prefix invariance after changing future tokens. Failures stop profiling. The numerical criterion is `abs(actual - expected) <= 1e-4 + 1e-3 * abs(expected)`.
- [WikiText-2 raw validation](https://huggingface.co/datasets/Salesforce/wikitext/tree/main/wikitext-2-raw-v1) rows are joined with two newlines and tokenized once. Chunks overlap by one token so every target after the first is scored exactly once, including the final short chunk. PPL is `exp(sum NLL / target count)`. Eligible modes satisfy `PPL <= 1.05 * Full PPL` at that length.
- Each of the 20 configurations runs in a fresh Linux process. Defaults are two Torch threads, three warm-ups and 30 timed forwards. The lookup table stores median and P95 forward latency and the high-water mark of process RSS in MiB, including loading and warm-up. A full vocabulary projection can dominate memory. Timing excludes tokenization and validation scoring.

### Phase 2 · Selection and evaluation

| Policy | Rule |
| --- | --- |
| Full | Full on every request |
| Fixed | Local with `--fixed 256` |
| Threshold | Full through `--threshold 512`, then fixed Local |
| Adaptive | Filter by validation quality, memory budget and remaining time. Prefer the lowest PPL, then lower P95 and RSS. |

One decision applies to all layers on shared weights. If no eligible mode within the memory budget fits the remaining time, select the fastest such mode and mark it as best effort. If memory allows none, reject the request and count a miss. P95 gives an empirical estimate with no hard deadline guarantee.

The default replay uses 40 requests per scenario, a fixed seed of 5, exponential interarrival times, offered loads of 0.5, 0.9 and 1.2 relative to reciprocal mean Full median latency, and deadlines of 0.85 or 1.5 times the length-specific Full P95. Memory budgets alternate between 110% of the largest peak and the median eligible peak for that length. Baselines ignore budgets so the report can show violations.

The first-come, first-served queue runs on a virtual clock. Actual CPU times for input preparation, selection, switching and inference advance the clock. Remaining time subtracts queue delay and preparation. Response time includes queue delay plus all service overhead. Request PPL is measured from the returned logits after stopping the timer. Phase 2 memory uses the profiled process peaks. Loads and budgets are simulated, and results depend on the machine.

## Files and reproducibility

| Path | Contents |
| --- | --- |
| `rt_attention/attention.py`, `model.py` | Attention kernels, model and data loading |
| `rt_attention/quality.py`, `verify.py` | Numerical tests and validation scoring |
| `rt_attention/selector.py`, `experiment.py` | Cost model, policies and CPU replay |
| `rt_attention/report.py`, `package.py` | Figures, PDF and course submission ZIP |
| `tests/` | Unit, small GPT-NeoX and end-to-end demo tests |
| `runs/<mode>/Results/` | Environment and scenario JSON, raw timings, checks, quality, fitted profile, request traces and strategy summaries |
| `runs/<mode>/Figures/` | Report pages as PNG files for the presentation |

CSV window 0 means Full, and -1 means rejected. The output directory, model caches and virtual environment are excluded from Git. Record the commit alongside each run. GitHub Actions runs tests on pushes and pull requests. A manual workflow run also executes and archives the real-model quick experiment.

For the 5–7 minute presentation, explain the blocked kernel and scheduler, demonstrate a run, then discuss the quality threshold, P95 latency, process memory, deadline misses and switching overhead from your measured results.
