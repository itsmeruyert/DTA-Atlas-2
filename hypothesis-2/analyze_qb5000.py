"""Reproduce the QB5000 group counts and MAEs from saved runs."""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize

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



def save_heatmap(summary, n_pairs):
    figure, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    figure.patch.set_facecolor("white")
    figure.subplots_adjust(left=0.30, right=0.96, bottom=0.12, top=0.81,
                           hspace=0.6, wspace=0.32)
    figure.text(0.5, 0.954, "Prediction error by neighbourhood sparsity",
                ha="center", size=21, weight="bold")
    figure.text(0.5, 0.909, f"QB5000 · {n_pairs:,} shared pairs · Mean absolute error (MAE)",
                ha="center", size=12, color="#34485e")

    models = [
        ("Boltz-2 · pIC50", "boltz2_mae_pIC50", "PuBu"),
        ("CheMLT-F · pKd", "chemltf_raw_davis_mae_vs_pKd", "PuBu"),
    ]
    molecule_methods = [
        ("molecule_euclidean", "Molecular embeddings\nEuclidean distance"),
        ("molecule_tanimoto", "Morgan fingerprints\nTanimoto distance"),
    ]
    for column, (model, metric, palette) in enumerate(models):
        scale = Normalize(summary[metric].min(), summary[metric].max())
        for row, (method, label) in enumerate(molecule_methods):
            axis = axes[row, column]
            data = summary.loc[summary["molecule_metric"].eq(method)]
            axis.imshow(data[metric].to_numpy().reshape(2, 2), cmap=palette,
                        norm=scale, interpolation="nearest", aspect="auto")
            for index, record in enumerate(data.itertuples(index=False)):
                y, x = divmod(index, 2)
                mae = getattr(record, metric)
                color = "white" if scale(mae) > 0.53 else "#162a3d"
                axis.text(x, y - 0.08, f"{mae:.2f}", ha="center", va="center",
                          size=21, weight="bold", color=color)
                axis.text(x, y + 0.23, f"{record.n_pairs:,} pairs", ha="center",
                          va="center", size=10, color=color)
            axis.set_xticks([0, 1], labels=["Dense", "Sparse"])
            axis.set_yticks([0, 1], labels=["Dense", "Sparse"])
            axis.tick_params(axis="both", length=0, pad=7)
            axis.set_xlabel("Molecule")
            if column == 0:
                axis.set_ylabel("Protein")
                position = axis.get_position()
                figure.text(0.025, (position.y0 + position.y1) / 2, label,
                            size=10, weight="bold", va="center", color="#34485e")
            if row == 0:
                axis.set_title(model, size=14, weight="bold", pad=12)
            for spine in axis.spines.values():
                spine.set_visible(False)

    figure.text(0.5, 0.037, "Both rows use Euclidean distance between protein embeddings.",
                ha="center", size=10, color="#34485e")
    figure.savefig(HERE / "original_qb5000_heatmap.png", dpi=180)
    plt.close(figure)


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
    save_heatmap(summary, len(successful))
    print(summary.to_string(index=False))
    print(f"Successful Boltz-2 outputs: {len(successful):,} of {len(pairs):,}")


if __name__ == "__main__":
    main()
