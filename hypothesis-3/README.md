# Hypothesis 3: Can past errors help us estimate error on new pairs?

[Main README](../README.md) · [Hypothesis 2](../hypothesis-2/README.md)

## Original experiment

We started with 5,000 Boltz-2 pairs. Of the 4,000 reference pairs, 3,972 had successful predictions. Of the 1,000 test pairs, 997 did. For each test pair, we looked for reference pairs with the same protein or the same molecule. A test pair needed at least three matches to be scored.

The baseline averages the errors from all matches. The neighbour score uses up to five of the closest matches. For a fixed protein, we compare Morgan fingerprints with Tanimoto similarity. For a fixed molecule, we compare proteins using their 3-mers. We sort by estimated error, keep the top quarter, and then calculate the actual MAE of those predictions.

| Direction | Eligible test pairs | MAE on all eligible pairs | Top-quarter MAE, baseline | Top-quarter MAE, neighbours |
| --- | ---: | ---: | ---: | ---: |
| Same protein | 619 | 1.153 | 0.941 | 0.884 |
| Same molecule | 39 | 1.123 | 0.643 | 0.554 |

The same-molecule result is based on only 10 pairs in the top quarter. Each ranking chooses its own subset.

## Deep Learning extension

The extension adds an MLP that predicts the size of an affinity error from fixed drug and protein features. On the same 619 pIC50 test pairs, its top-quarter MAE was 0.966. The neighbour score was better on this split, but the protein bootstrap interval for its improvement over the simple average includes zero (−0.083 to 0.230). The [full report](../results/dl/REPORT.md) covers the fallback scores, unseen scaffolds, newer records, and the separate CheMLT-F pKd experiment.

## Files

| | Links |
| --- | --- |
| Code | [Baseline evaluation](../scripts/evaluate_confidence.py) · [DL experiments](../scripts/run_dl_experiments.py) · [Boltz-2 inference](../scripts/run_boltz.py) |
| Inputs | [Boltz-2 pIC50](../data/boltz2_pic50_predictions.csv) · [CheMLT-F pKd](../data/chemltf_pkd_predictions.csv) · [BindingDB dates](../data/pic50_bindingdb_dates.csv) |
| Baseline results | [Summary](../results/held_out_summary.csv) · [Same-protein scores](../results/same_protein_scores.csv) · [Same-molecule scores](../results/same_molecule_scores.csv) |
| DL results | [Coverage plot](../results/dl/risk_coverage.png) · [Coverage CSV](../results/dl/risk_coverage.csv) · [Bootstrap](../results/dl/bootstrap_and_counts.json) · [All per-pair outputs](../results/dl/) |

The [main README](../README.md#run-the-analyses) has the setup and evaluation commands. To generate new predictions on a Linux GPU machine with Boltz-2 installed, run `python scripts/run_boltz.py --boltz boltz --gpus 0`.
