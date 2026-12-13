# Data Quality Intelligence Lab

### Find the messy data that is quietly breaking your model, then prove which fix actually works.

Most ML projects blame the algorithm when the real problem is the data: blank cells, duplicate rows, mislabelled
examples, a column that secretly leaks the answer. **DQIL** finds those problems, lets you inject them on purpose to
measure their damage, and tests every cleaning strategy on clean held-out data so you learn what *really* helps.

![Overview: load a dataset and explore every column](docs/screenshots/overview.png)

---

## What you get

- **Point-and-click dashboard.** Load a sample dataset or upload your own CSV or Excel file. No code needed.
- **Instant diagnosis.** A 0–100 quality score, missing-value heatmaps, duplicate and outlier checks, label-noise estimates, leakage detection, and a suggested fix.
- **Break it on purpose.** A corruption lab injects missing values, label noise, duplicates, outliers, category typos and target leakage into a *copy* of your data.
- **Fair comparisons.** Each fix is compared with doing nothing, on the same split and the same model, with paired statistics and multiple-comparison correction.
- **Reports you can share.** Download CSV tables, diagnostics, and a full PDF research report.
- **Ready to deploy.** Runs locally in two commands, in Docker, or on Streamlit Community Cloud. See [docs/DEPLOY.md](docs/DEPLOY.md).

---

## Quick start (about 3 minutes)

You need **Python 3.10 or newer**. Check with `python --version` (or `python3 --version` on Mac/Linux).

**1. Open a terminal in the project folder** (the folder that contains this README).

**2. Create an environment and install everything:**

<details open>
<summary><b>Mac / Linux</b></summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
</details>

<details>
<summary><b>Windows (PowerShell)</b></summary>

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
</details>

**3. Start the dashboard:**

```bash
streamlit run app/dashboard.py
```

Open **http://localhost:8501** in your browser (the app does not open a window by itself). Stop it any time with `Ctrl + C`.

> Always start the app from the project folder, so the settings in `.streamlit/config.toml` are applied.

**Want to check that everything works?** Run the test suite (about 20 seconds):

```bash
pip install -r requirements-dev.txt
PYTHONPATH=src pytest -q          # Windows PowerShell: $env:PYTHONPATH="src"; pytest -q
```

Or, if you have `make`: `make install`, `make test`, `make run`.

---

## A tour of the dashboard

The sidebar walks you through a simple path. Start at the top and work down.

| Section | Page | What you do there |
|---|---|---|
| **Start** | **Overview** | Load a sample or upload a file, pick the target column, and see every column at a glance. |
| **Diagnose** | **Missing values** | See where the gaps are (heatmap), whether they travel together, and which columns are critical (over 20% empty). |
| **Diagnose** | **Quality report** | Read the 0–100 score, each finding by severity, and the suggested fix. |
| **Experiment** | **Corruption lab** | Tick the defects you want to inject and compare before and after. |
| **Experiment** | **Run & compare** | Train models on the corrupted training data, apply each fix, and see which gains are real. |
| **Experiment** | **Statistics** | Confidence intervals, paired tests, ablations and ANOVA, with plain-English captions. |
| **Export** | **Reports & downloads** | Download CSVs and a PDF report. |

![Missing values: a heatmap of gaps and a correlation view of how they cluster](docs/screenshots/missing-values.png)

![Corruption lab: inject defects and see the effect](docs/screenshots/corruption-lab.png)

![Run & compare: which remediation strategy actually helps](docs/screenshots/run-and-compare.png)

---

## Use your own data

Upload a **CSV, TSV, or Excel** file (up to **50 MB**) on the Overview page. The dashboard checks it for you and tells you, in plain words, if something needs fixing:

| Checked automatically | What happens |
|---|---|
| Unsupported file type, empty file, unreadable file | Blocked, with a clear message |
| Fewer than 30 usable rows | Blocked (too little data for reliable statistics) |
| Target with one value, or a class with only one row | Blocked (nothing to predict, or it cannot be split) |
| Rows with an empty target | Removed, and you are told how many |
| Constant, empty, mostly-empty or ID-like columns | Warning, with the column names |
| Very large files (over 100,000 rows) | Warning: experiments use a fast, class-preserving sample |

Your original file is **never modified**. Everything runs on the copy loaded into the session.

---

## Run experiments from the command line

The dashboard is great for exploring. For the full, reproducible study, use the experiment runner:

```bash
# Reduced study on the offline datasets (minutes, not hours)
python experiments/run_experiments.py --config configs/quick.yaml --stage run --datasets breast_cancer
python experiments/run_experiments.py --config configs/quick.yaml --stage analyze

# Full study (needs internet for OpenML datasets; hours on a laptop)
python experiments/run_experiments.py --config configs/experiment_config.yaml
```

Results land in `results/` (tables, figures, and `reports/research_report.pdf`). Raw results are saved per dataset, so long runs can be split and resumed.

---

## Deploy in one of three ways

| Option | Best for | Steps |
|---|---|---|
| **Streamlit Community Cloud** | Sharing a link for free | Push to GitHub, then pick `app/dashboard.py` on share.streamlit.io |
| **Docker** | Any server or cloud (Render, Cloud Run, a VM) | `docker build -t dqil . && docker run -p 8501:8501 dqil` |
| **Local network** | A team on the same office network | `streamlit run app/dashboard.py --server.address 0.0.0.0` |

Step-by-step instructions, including troubleshooting, are in **[docs/DEPLOY.md](docs/DEPLOY.md)**.

---

## Project layout

```
app/                  Streamlit dashboard (views, charts, state, theme)
src/dqil/             The library: ingestion, profiling, corruption, remediation,
                      models, evaluation, statistics, reporting
experiments/          Command-line experiment runner
configs/              Experiment settings (quick.yaml, experiment_config.yaml)
results/              Shipped results of the reduced study
reports/              Research report (PDF)
tests/                71 tests: library, validation, and every dashboard page
docs/                 Methodology, deployment guide, screenshots
.streamlit/           Server and theme settings
Dockerfile, Procfile  Deployment files
```

---

## How it stays honest

- **The test set is never corrupted and never used to fit anything.** Every measurement is made on clean held-out data.
- **Corruption touches the training split only**, so duplicates cannot leak across the split.
- **Every preprocessing statistic is learned from training data only**: imputation values, clipping bounds, scalers, SMOTE neighbours.
- **Fair comparisons.** Each strategy is paired with the untreated baseline on the same split, seed and model.
- **Multiple comparisons are corrected** (Holm), and failed fits are reported, never silently dropped.
- **Fixed rules, not tuned rules.** The suggested fix uses thresholds chosen in advance (see [docs/methodology.md](docs/methodology.md)).

---

## What the shipped study found

The reduced study uses three datasets, five models, three seeds and nine corruption scenarios (5,175 model fits). Three seeds means low statistical power, so treat these as **exploratory**.

- **Target leakage** is by far the most damaging defect. Dropping the leaky feature recovers most of the loss.
- **Outliers** hurt logistic regression and neural nets much more than tree ensembles.
- **Label noise** hurts a single decision tree most. A random forest is nearly immune at these rates.
- **Aggressive cleaning is not free.** SMOTE and class weights hurt under label noise.
- **Learning which fix to apply did not beat simple rules** at this scale. More datasets are needed.

---

## Limitations

- The shipped results use synthetic data plus one small real dataset. The Adult, Bank Marketing and Credit Card Fraud loaders exist but were **not run** here (no internet in the build environment). Run `configs/experiment_config.yaml` to produce them.
- Corruptions are synthetic, and MCAR/MAR missingness is simple. Findings may not transfer to naturally messy data.
- The label-noise estimate includes irreducible error. The leakage check looks at one feature at a time.
- Models use fixed, untuned hyper-parameters on purpose, to isolate the effect of the data.

---

## Use it from Python

```python
from dqil.ingestion.loader import load_builtin
from dqil.profiling.profiler import profile
from dqil.corruption.simulator import apply_corruptions
from dqil.evaluation.runner import run_grid

ds = load_builtin("breast_cancer")
print(profile(ds.X, ds.y).summary())            # quality score, duplicates, ...

Xc, yc, log, _ = apply_corruptions(ds.X, ds.y.to_numpy(), [{"type": "missing", "rate": 0.2}], seed=0)
results = run_grid({"breast_cancer": (ds.X, ds.y)}, [[{"type": "missing", "rate": 0.2}]],
                   strategies=["impute_knn", "full"], models=["logreg", "rf"], seeds=(0, 1), verbose=False)
print(results.groupby(["scenario", "strategy"])["f1"].mean())
```

Install the library itself with `pip install -e ".[app,dev]"` from the project folder.

---
Technical Paper: ![docs/Technical_paper.pdf](docs/Technical_paper.pdf)
## More

- [docs/methodology.md](docs/methodology.md): definitions, hypotheses and design rationale
- [docs/DEPLOY.md](docs/DEPLOY.md): running and deploying, step by step
- [data/README.md](data/README.md): where downloaded datasets are cached
