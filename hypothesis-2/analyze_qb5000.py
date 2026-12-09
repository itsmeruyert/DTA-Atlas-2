"""Reproduce the QB5000 group counts and MAEs from saved runs."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
METHODS = ("molecule_tanimoto", "molecule_euclidean")
GROUPS = [("dense", "dense"), ("dense", "sparse"),
          ("sparse", "dense"), ("sparse", "sparse")]


def read_results():
    columns = ["pair_id", "protein_sequence", "ligand_inchikey",
               "pKd_median", "predicted_davis_raw", "pIC50_median"]
    chemltf = pd.read_csv(HERE / "chemltf_5000_errors.csv", usecols=columns)
    sparsity = pd.read_csv(HERE / "pair_sparsity.csv").drop(columns="abs_error_pKd")
    boltz = pd.read_csv(HERE / "boltz_predictions.csv").rename(
        columns={"pIC50_median": "boltz_measured_pIC50"}
    )
    pairs = chemltf.merge(sparsity, on="pair_id", validate="one_to_one")
    pairs = pairs.merge(boltz, on="pair_id", validate="one_to_one")
    if len(pairs) != 5000:
        raise ValueError(f"Expected 5,000 identical pair IDs across all files, got {len(pairs)}")
    if not np.allclose(pairs["pIC50_median"], pairs["boltz_measured_pIC50"]):
        raise ValueError("The two saved runs disagree on the experimental pIC50 labels")
    pairs["abs_error_pKd"] = (pairs["predicted_davis_raw"] - pairs["pKd_median"]).abs()
    pairs["abs_error_pIC50"] = (pairs["predicted_pIC50"] - pairs["pIC50_median"]).abs()
    return pairs


def unique_entity_median(pairs, entity, metric):
    if pairs.groupby(entity)[metric].nunique(dropna=False).gt(1).any():
        raise ValueError(f"Inconsistent {metric} for the same {entity}")
    return float(pairs.drop_duplicates(entity)[metric].median())


def main():
    pairs = read_results()
    protein_cutoff = unique_entity_median(pairs, "protein_sequence", "protein_euclidean")
    successful = pairs.loc[pairs["status"].eq("ok")].copy()
    successful["protein_group"] = np.where(
        successful["protein_euclidean"].le(protein_cutoff), "dense", "sparse"
    )
    rows = []
    for method in METHODS:
        cutoff = unique_entity_median(pairs, "ligand_inchikey", method)
        selected = successful.dropna(subset=[method, "protein_euclidean"]).copy()
        selected["molecule_group"] = np.where(selected[method].le(cutoff), "dense", "sparse")
        groups = selected.groupby(["protein_group", "molecule_group"])
        for protein, molecule in GROUPS:
            group = groups.get_group((protein, molecule))
            rows.append({
                "molecule_metric": method,
                "protein_cutoff": protein_cutoff,
                "molecule_cutoff": cutoff,
                "protein_group": protein,
                "molecule_group": molecule,
                "n_pairs": len(group),
                "chemltf_raw_davis_mae_vs_pKd": group["abs_error_pKd"].mean(),
                "boltz2_mae_pIC50": group["abs_error_pIC50"].mean(),
            })
    summary = pd.DataFrame(rows)
    summary.to_csv(HERE / "qb5000_group_metrics.csv", index=False, float_format="%.10g")
    print(summary.to_string(index=False))
    print(f"Successful Boltz-2 outputs: {len(successful):,} of {len(pairs):,}")


if __name__ == "__main__":
    main()
