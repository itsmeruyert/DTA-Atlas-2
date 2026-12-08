# Confidence ranking experiments

We evaluated how well confidence scores identify affinity predictions with smaller absolute errors. A lower score means higher confidence. For each method, we sorted the same evaluation pairs and measured the observed affinity mean absolute error (MAE) among the top 5%, 10%, and subsequent 5-point increments up to 100%. Methods can retain different pairs at the same coverage. The input affinity predictions were held fixed throughout.

![Risk–coverage curves for the shared eligible pairs](risk_coverage.png)

## pIC50 · Boltz-2

| Evaluation set | Eligible pairs | Retained at 25% | Same-protein average | Tanimoto neighbours | Neural network |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original held-out split | 619 | 155 | 0.941 | **0.884** | 0.966 |
| Unseen scaffolds | 530 | 133 | 0.981 | **0.924** | 1.040 |
| Newer BindingDB records | 197 | 50 | 1.002 | **0.961** | 1.014 |

The original split contained 3,972 successful reference predictions and 997 successful held-out predictions. The observed MAE across all 619 eligible held-out predictions was 1.153. The rank correlations between estimated and observed error were 0.292 for the same-protein average, 0.313 for Tanimoto neighbours, and 0.217 for the neural network.

The neighbour improvement over the same-protein average at 25% coverage was **0.057 pIC50 units**, with a **95% percentile interval of [−0.083, 0.230]**. We sampled 124 held-out UniProt protein groups with replacement in each of 3,000 resamples. We kept their rows together, reapplied both rankings at 25%, and subtracted neighbour MAE from same-protein-average MAE. The interval includes zero. It estimates test-set uncertainty conditional on the fixed reference set and scoring methods.

### Fallback for 378 pIC50 pairs

The global-mean fallback assigns every ineligible pair the mean absolute error of the reference set. The MLP gives these pairs individual predictions of absolute error.

| Evaluation on the 378 ineligible pairs | Global mean | Neural network |
| --- | ---: | ---: |
| Observed affinity MAE for the highest-confidence quarter | 1.284 | **1.166** |
| MAE of the estimated errors across all 378 pairs | **0.807** | 0.859 |
| Spearman rank correlation | Tied scores | 0.049 |

The global mean yields tied scores. Its top-quarter MAE is the expected MAE under a uniform tie break. When scoring all 997 original held-out predictions, using Tanimoto neighbours where available and the global mean elsewhere gave a top-quarter MAE of **0.889**. Using the MLP for the fallback gave **0.986**. When a pooled ranking has ties, the evaluator breaks them by pair ID. These results support using the global-mean fallback for this dataset.

### Generalization checks

The unseen-scaffold subset contains 887 held-out pairs whose non-empty Bemis–Murcko scaffolds were absent from the entire reference set. Of these, 530 qualified for the matched comparison. The temporal check refit the MLP and rebuilt both neighbour estimates using 2,009 reference pairs whose BindingDB records were all added before January 1, 2026. It evaluated 419 original held-out pairs whose records were all added on or after that date. BindingDB addition dates are a proxy for when records became available. The temporal test measures generalization across that split and does not establish whether Boltz-2 encountered related records during pretraining. Its eligible-subset rank correlations were near zero, so the top-quarter result alone offers limited evidence of stable temporal ranking.

## pKd · CheMLT-F

| Evaluation set | Eligible pairs | Retained at 25% | Same-protein average | Tanimoto neighbours | Neural network |
| --- | ---: | ---: | ---: | ---: | ---: |
| Held-out pKd split | 446 | 112 | 0.789 | **0.669** | 0.709 |
| Unseen scaffolds | 139 | 35 | 0.681 | **0.637** | 0.755 |

The pKd experiment used archived CheMLT-F predictions against measured BindingDB Kd values. We aggregated the 3,774 source rows into 2,975 unique protein-sequence and ligand-InChIKey pairs using median measured and predicted pKd. We then split them into 2,380 reference and 595 held-out pairs with seed 42. Of the held-out pairs, 156 had unseen scaffolds. The top-quarter neighbour improvement over the same-protein average was 0.120 pKd units, with a protein-bootstrap 95% interval of [−0.048, 0.319] across 79 protein groups. This is a separate endpoint and model benchmark. Overlap with the original CheMLT-F training data was not assessed.

## Neural network and baselines

For each endpoint, we trained a separate multilayer perceptron with hidden layers of 64 and 32 units to predict the absolute difference between the archived affinity prediction and the measurement. The two frozen input embeddings were 64-dimensional truncated-SVD projections of Morgan fingerprint bits and normalized protein 3-mer frequencies. We fitted both unsupervised projections on unique reference entities and froze them before training the network. The MLP used early stopping within the reference data. We clamped negative estimates to zero at inference.

The same-protein baseline averaged all reference errors for the same protein sequence. Tanimoto ranking averaged the errors of up to five closest reference molecules for that sequence. Both required at least three available reference molecules. We used the identical eligible cohort and coverage counts for the three-way comparison.

## Reproducibility

- [Experiment code](../../scripts/run_dl_experiments.py)
- [pIC50 prediction archive](../../data/boltz2_pic50_predictions.csv) and [BindingDB addition dates](../../data/pic50_bindingdb_dates.csv)
- [pKd prediction archive](../../data/chemltf_pkd_predictions.csv)
- [Coverage metrics](risk_coverage.csv) and [bootstrap intervals and sample counts](bootstrap_and_counts.json)
- [pIC50 per-pair scores](pic50_scores.csv), [pKd per-pair scores](pkd_scores.csv), and [temporal pIC50 scores](pic50_newer_records_scores.csv)
