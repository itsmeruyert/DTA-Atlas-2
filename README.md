# G04 DTA Atlas II

DTA Atlas II studies how to tell which Boltz-2 drug–target affinity predictions are likely to have smaller errors. The current benchmark estimates confidence from errors on related drug–target pairs and evaluates the resulting rankings on held-out measurements.

## Held-out pIC50 results

The original Boltz-2 run used 5,000 pairs, including 4,000 reference pairs and 1,000 designated held-out pairs. Predictions succeeded for 3,972 reference pairs and 997 held-out pairs. A pair was eligible for a ranking if it had at least three reference neighbours in the relevant group.

| Direction | Eligible | MAE on eligible pairs | Top 25% retained | Same-group average MAE | Neighbour ranking MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Same protein | 619 / 997 | 1.153 | 155 | 0.941 | 0.884 |
| Same molecule | 39 / 997 | 1.123 | 10 | 0.643 | 0.554 |

MAE measures the actual Boltz-2 error against experimental pIC50 for the selected pairs. Each ranking selects its own subset. In the same-protein experiment, the observed improvement at 25% coverage was 0.057 pIC50 units. The sample for the same-molecule experiment is small.

The same-group estimate averages all available reference errors for the protein sequence or ligand InChIKey. The neighbour estimate averages up to five reference errors. Same-protein comparisons use Tanimoto similarity between Morgan fingerprints (radius 2, 2,048 bits, chirality enabled). Same-molecule comparisons use Jaccard similarity between protein 3-mer sets. Lower estimated error ranks first.

## Reproduce the benchmark

From the repository root, with Python 3.12:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/evaluate_confidence.py
```

- [Prediction data](data/boltz2_pic50_predictions.csv) contains the 5,000 original input rows, the saved model outputs, the reference or held-out assignment, and run status. Experimental pIC50 measurements come from BindingDB.
- [Summary metrics](results/held_out_summary.csv) include full-coverage subset MAE, top-quarter MAE, and Spearman correlation across eligible pairs.
- [Same-protein scores](results/same_protein_scores.csv) and [same-molecule scores](results/same_molecule_scores.csv) contain per-pair estimated and observed errors.

The evaluation starts from saved Boltz-2 predictions and runs on CPU. To regenerate the predictions on a Linux GPU machine with Boltz-2 installed, use the inference launcher and set the available GPU indices:

```bash
python scripts/run_boltz.py --boltz boltz --gpus 0
```

The launcher uses single-sequence inputs and converts the saved affinity output using `pIC50 = 6 − affinity_pred_value`, as in the original run. It writes outputs under `boltz_run/`. The archived prediction table is the input for reproducing the reported benchmark.

## Completed Deep Learning experiments

The [experiment report](results/dl/REPORT.md) presents the coverage curves, the protein bootstrap, the fallback for sparse reference groups, the unseen-scaffold and newer-record checks, and the frozen-embedding neural network. It reports Boltz-2 pIC50 and CheMLT-F pKd in separate tables.

At 25% coverage on the 619 shared pIC50 pairs, observed MAE was **0.941** for the same-protein average, **0.884** for Tanimoto neighbours, and **0.966** for the neural network. The protein-bootstrap 95% interval for the neighbour improvement over the same-protein average was **[−0.083, 0.230]**.

After installing the dependencies above, rerun the full extension with:

```bash
python scripts/run_dl_experiments.py
```


## Hypothesis 2 · Sparsity and affinity error

The [Hypothesis 2 results](hypothesis-2/README.md) document the QB5000 runs, archived inputs, and the protein and molecule sparsity analysis.
