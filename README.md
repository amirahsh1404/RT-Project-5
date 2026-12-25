# Phase 1 · Full and Local attention on CPU

Real-Time Systems · Project 5

This experiment compares Full attention and four fixed Local windows on Pythia-70m. It checks numerical correctness, measures process memory and CPU latency, and identifies the windows that keep WikiText-2 perplexity within 5% of Full.

## **How to run**

**For the complete Phase 1 experiment, run [Project5.ipynb](Project5.ipynb) on a Google Colab CPU runtime, or follow the Linux commands below.** The first run downloads the public model and validation split from Hugging Face. No GPU or training is required.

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

**Run Phase 1 and build the submission ZIP**

```bash
python -m rt_attention
python -m rt_attention.package runs/full
```

**Open `runs/full/Report.pdf` for the results.** The bundle at `runs/full/Project5-Phase1-full.zip` contains the report, figures, CSVs, settings, README, notebook, code and tests. Add your group details before submitting.

| Command | Purpose |
| --- | --- |
| `python -m rt_attention --mode quick` | Check real weights and 2,049 validation tokens with short timings |
| `OPENBLAS_NUM_THREADS=1 python -m rt_attention --mode demo` | Exercise the pipeline without downloads using a tiny synthetic NumPy fixture |
| `python -m rt_attention phase1 --out runs/trial` | Check correctness, measure CPU costs and PPL, and produce the Phase 1 report |
| `python -m rt_attention report --out runs/trial` | Rebuild figures and PDF from saved measurements |
| `python -m rt_attention --help` | Show all parameters |

Only `full` scores the entire validation split. The `quick` and `demo` reports are marked as test runs. The demo and report generator need only NumPy, Matplotlib and psutil. The GPT-NeoX test is skipped if its dependencies are missing.

Full CPU validation can take hours. Rerun an interrupted Phase 1 command with the same code, settings and output path to reuse completed timings and per-configuration NLL checkpoints. Use a fresh `--out` for a new experiment. Keep outputs on persistent storage when using a temporary runtime.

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
- Each of the 20 configurations runs in a fresh Linux process. Defaults are two Torch threads, three warm-ups and 30 timed forwards. The lookup table stores median and P95 forward latency and the high-water mark of process RSS in MiB (Linux `VmHWM`), including loading and warm-up. A full vocabulary projection can dominate memory. Timing excludes tokenization and validation scoring.

### Baseline results

Each configuration is benchmarked independently. The 20 rows of `profile.csv` cover Full and four fixed windows at every length. The 24 rows of `baselines.csv` also include a fixed length threshold using the same measurements. This additional baseline uses Full for lengths up to 512 and Local with a 256-token window for longer sequences. The threshold and window are fixed experimental choices.

### Report and raw measurements

The PDF contains environment and implementation tables, numerical errors, per-length quality and eligibility, the CPU cost table, and plots of PPL, median latency and peak RSS. The raw CSVs preserve each timing sample, correctness comparison and validation NLL sum. The notebook displays these results before exporting the archive.

## Files and reproducibility

| Path | Contents |
| --- | --- |
| `rt_attention/attention.py`, `model.py` | Attention kernels, model and data loading |
| `rt_attention/quality.py`, `verify.py` | Numerical tests and validation scoring |
| `rt_attention/experiment.py` | CPU measurement, summaries and static baselines |
| `rt_attention/report.py`, `package.py` | Figures, PDF and course submission ZIP |
| `tests/` | Attention, profiling, GPT-NeoX and end-to-end tests |
| `runs/<mode>/Results/` | Environment JSON, raw timings, checks, quality, profile and baseline summaries |
| `runs/<mode>/Figures/` | Report pages as PNG files for the presentation |

CSV window 0 denotes Full attention. The output directory, model caches and virtual environment are excluded from Git. Record the commit alongside each run. GitHub Actions runs tests on pushes and pull requests. A manual workflow run also executes and archives the real-model quick experiment.

For the 5–7 minute presentation, explain the blocked kernel, demonstrate a run and use the measured results to discuss the 5% quality rule, median and P95 latency, and peak process memory.
