# G04 · DTA Atlas II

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

## Deep Learning extension

- [ ] Compare both baseline rankings across coverage levels and estimate the uncertainty of their 25%-coverage MAE difference with a protein-cluster bootstrap.
- [ ] Evaluate a fallback confidence score for the 378 successful held-out pairs ineligible for same-protein scoring.
- [ ] Check generalization on newer measurements or withheld molecular scaffolds. Report pKd and pIC50 separately.
- [ ] Train a small neural network on frozen drug and protein embeddings to predict absolute error. Compare it with both baselines at matched coverage on the same held-out pairs.
