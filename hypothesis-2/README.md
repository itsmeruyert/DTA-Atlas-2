# Hypothesis 2 · Does local sparsity predict affinity error?

[Project overview](../README.md) · [Hypothesis 3](../hypothesis-3/README.md)

We expected drug–target pairs with sparse neighbourhoods to be harder to predict. We tested this on the QB5000 BindingDB benchmark. All 5,000 pairs had saved CheMLT-F predictions, and 4,555 had usable Boltz-2 predictions. The group comparison uses those same 4,555 pairs for both models.

## Main result

| Protein neighbourhood | Molecule neighbourhood | Pairs | CheMLT-F MAE vs. pKd | Boltz-2 MAE in pIC50 |
| --- | --- | ---: | ---: | ---: |
| Dense | Dense | 1,210 | 2.13 | 1.31 |
| Dense | Sparse | 1,289 | 1.65 | 1.17 |
| Sparse | Dense | 747 | 2.06 | 1.32 |
| Sparse | Sparse | 1,309 | **1.42** | **1.02** |

The sparse–sparse group had the lowest observed MAE for both models, opposite to the hypothesis. It also had the lowest observed MAE when molecular sparsity was calculated from embeddings. The comparison is descriptive. Group composition and affinity distributions can affect MAE, and each model is evaluated on a different endpoint.

![Original QB5000 sparsity heatmap](original_qb5000_heatmap.png)

## How the analysis works

- Protein sparsity is the mean Euclidean distance to the five nearest other protein embeddings.
- Molecule sparsity is the mean distance to the five nearest other molecules. The primary measure uses `1 − Tanimoto similarity` on 2,048-bit Morgan fingerprints with radius 2 and chirality. The sensitivity analysis uses Euclidean distance between molecular embeddings.
- The cutoffs come from all unique QB5000 entities, before restricting the evaluation to pairs with both predictions. The 985 proteins have a median Euclidean score of 21.046. The 3,998 molecules have a median Tanimoto distance of 0.486. Scores at or below the median are dense.
- For each group, MAE is the mean of the absolute differences between saved predictions and experimental values. The CheMLT-F column compares its raw Davis-head output with experimental pKd. The model output's calibration on BindingDB is uncertain. The Boltz-2 column uses the original pIC50 conversion, `6 − affinity_pred_value`.

## Earlier runs and sensitivity checks

| Run | What it found |
| --- | --- |
| Boltz-2 1,000-pair pilot | 992 usable predictions across 100 query proteins. Mean five-neighbour cosine distance using native two-window embeddings had Spearman ρ = 0.049 (95% bootstrap CI −0.144 to 0.228) against protein-level MAE. The reference was a separate benchmark protein set. |
| Davis/MMseqs2 comparison | Among 316 matched main-analysis proteins at 50% sequence coverage, ρ was 0.227 for embedding distance and 0.144 for sequence distance against MAE. The bootstrap CI for their paired difference was −0.067 to 0.232. |
| QB5000 weighted protein windows | An exploratory sensitivity run using weighted protein windows. The archived distance table and plot preserve the alternative representation. |

The pilot, Davis comparison, and QB5000 use different cohorts and reference definitions. Their correlations describe their respective runs.

## Reproduce the tables

From the repository root, with the Python dependencies installed:

```bash
python hypothesis-2/analyze_qb5000.py
```

- [Group metrics for both molecular distances](qb5000_group_metrics.csv)
- [CheMLT-F prediction archive](chemltf_5000_errors.csv), [Boltz-2 prediction archive](boltz_predictions.csv), and [pair sparsity scores](pair_sparsity.csv)
- [Boltz-2 pilot correlations](boltz1000_pilot_correlations.json), [run metadata](boltz1000_pilot_metadata.json), and [pilot plot](boltz1000_pilot_plot.png)
- [Davis/MMseqs2 archived comparison](davis_mmseqs2_comparison.json)
- [Weighted protein distances](protein_weighted_windows_euclidean.csv) and [sensitivity plot](weighted_protein_heatmap.png)
- Original GPU scripts for [cosine sparsity](run_qb_sparsity.py) and [Euclidean and Tanimoto sparsity](run_qb_euclidean_tanimoto.py). They require the separate CheMLT-F checkout, model weights, and its Python environment. The analysis command above uses saved outputs and runs on CPU.
