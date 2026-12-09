# G04 DTA Atlas II

CSCI494 Deep Learning project on when drug–target affinity predictions are likely to be wrong.

- [Hypothesis 2: Does sparsity affect prediction error?](hypothesis-2/README.md) The QB5000 runs compare errors in dense and sparse groups. [Heatmap](hypothesis-2/original_qb5000_heatmap.png) · [Group results](hypothesis-2/qb5000_group_metrics.csv)
- [Hypothesis 3: Can nearby pairs tell us which predictions to trust?](hypothesis-3/README.md) The held-out tests compare a simple average, a nearest-neighbour score, and a small neural network. [Baseline results](results/held_out_summary.csv) · [Deep Learning report](results/dl/REPORT.md)

The `hypothesis-2/` folder has its own data, scripts, and plots. For Hypothesis 3, see [`data/`](data/) for inputs, [`scripts/`](scripts/) for code, and [`results/`](results/) for outputs.

## Run the analyses

From the repository root with Python 3.12:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Hypothesis 2
python hypothesis-2/analyze_qb5000.py

# Hypothesis 3
python scripts/evaluate_confidence.py
python scripts/run_dl_experiments.py
```

The analysis scripts use saved affinity predictions and run on CPU.
