# G04 DTA Atlas II

CSCI494 Deep Learning project on drug–target affinity prediction errors. Hypothesis 2 studies how error varies with neighbourhood sparsity. Hypothesis 3 tests whether errors on related pairs can help rank new predictions by confidence.

## Start here

| Hypothesis | Research question | Key results |
| --- | --- | --- |
| [Hypothesis 2 · Sparsity and affinity error](hypothesis-2/README.md) | Do pairs in sparse protein or molecule neighbourhoods have higher prediction error? | [QB5000 heatmap](hypothesis-2/original_qb5000_heatmap.png) · [Group metrics](hypothesis-2/qb5000_group_metrics.csv) |
| [Hypothesis 3 · Confidence from related pairs](hypothesis-3/README.md) | Can errors on related pairs identify more reliable predictions on held-out data? | [Held-out baseline results](results/held_out_summary.csv) · [Deep Learning report](results/dl/REPORT.md) |

## Repository layout

| Location | Contents |
| --- | --- |
| [`hypothesis-2/`](hypothesis-2/) | QB5000 prediction files, sparsity analysis, plots, and earlier sensitivity runs. |
| [`hypothesis-3/`](hypothesis-3/) | Start here for the held-out benchmark, baseline comparisons, and neural confidence model. |
| [`data/`](data/) | Hypothesis 3 prediction tables and BindingDB date metadata. |
| [`scripts/`](scripts/) | Hypothesis 3 inference, evaluation, and neural network experiments. |
| [`results/`](results/) | Hypothesis 3 baseline metrics and per-pair outputs. The [`results/dl/`](results/dl/) folder contains the Deep Learning report, plots, and detailed metrics. |

## Reproduce the results

From the repository root with Python 3.12:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

| Analysis | Command |
| --- | --- |
| Hypothesis 2 · QB5000 sparsity | `python hypothesis-2/analyze_qb5000.py` |
| Hypothesis 3 · Held-out baselines | `python scripts/evaluate_confidence.py` |
| Hypothesis 3 · Deep Learning extension | `python scripts/run_dl_experiments.py` |

These commands use the saved predictions and can run on CPU.
