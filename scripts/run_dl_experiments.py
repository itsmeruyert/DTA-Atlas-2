"""Evaluate fixed confidence rankings and a neural absolute-error model."""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import DataStructs
from rdkit.Chem import MolFromSmiles
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from evaluate_confidence import ROOT, fingerprints, score_pairs

SEED = 42
COVERAGES = np.arange(1, 21) / 20
OUTPUT = ROOT / "results" / "dl"
RANKERS = ["same_protein_mean", "tanimoto_neighbors", "mlp"]
LABELS = {
    "same_protein_mean": "Same-protein average",
    "tanimoto_neighbors": "Tanimoto neighbours",
    "mlp": "Frozen-embedding MLP",
}


def main_splits():
    pic50 = pd.read_csv(ROOT / "data/boltz2_pic50_predictions.csv", low_memory=False)
    pic50 = pic50.loc[pic50["status"].eq("ok")].copy()
    pic50["absolute_error"] = (pic50["measured_pIC50"] - pic50["boltz2_pred_pIC50"]).abs()
    dates = pd.read_csv(ROOT / "data/pic50_bindingdb_dates.csv").set_index("pair_id")
    pic50["bindingdb_dates_added"] = pic50["pair_id"].map(dates["bindingdb_dates_added"])
    pkd_rows = pd.read_csv(ROOT / "data/chemltf_pkd_predictions.csv", low_memory=False)
    pkd = pkd_rows.sort_values("pair_id").groupby(
        ["protein_sequence", "ligand_inchikey"], sort=False, as_index=False
    ).agg({
        "pair_id": "first",
        "uniprot_id": "first",
        "ligand_smiles": "first",
        "true_pKd": "median",
        "chemltf_pred_pKd": "median",
    })
    pkd["absolute_error"] = (pkd["true_pKd"] - pkd["chemltf_pred_pKd"]).abs()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    # Each group is an exact protein-sequence and ligand-InChIKey pair.
    ref, test = next(splitter.split(pkd, groups=pkd["pair_id"]))
    return {
        "pIC50": (
            pic50[pic50["selection_group"].eq("multi_target")],
            pic50[pic50["selection_group"].eq("category_random")],
        ),
        "pKd": (pkd.iloc[ref], pkd.iloc[test]),
    }


def scaffold(smiles):
    return MurckoScaffold.MurckoScaffoldSmiles(mol=MolFromSmiles(smiles))


def kmer_frequencies(sequence):
    counts = {}
    total = len(sequence) - 2
    for i in range(total):
        token = sequence[i:i + 3]
        counts[token] = counts.get(token, 0) + 1
    return {token: count / total for token, count in counts.items()}


def frozen_embeddings(reference, heldout, fps):
    """Fit distinct unsupervised projections on unique reference entities."""
    features = []
    for column, describe in (
        ("ligand_smiles", lambda smiles: {str(bit): 1 for bit in fps[smiles].GetOnBits()}),
        ("protein_sequence", kmer_frequencies),
    ):
        ref_entities = reference[column].unique()
        vectorizer = DictVectorizer()
        ref_matrix = vectorizer.fit_transform([describe(entity) for entity in ref_entities])
        width = min(64, ref_matrix.shape[0] - 1, ref_matrix.shape[1] - 1)
        compressor = TruncatedSVD(n_components=width, random_state=SEED)
        compressor.fit(ref_matrix)
        all_entities = pd.concat([reference[column], heldout[column]]).unique()
        values = compressor.transform(vectorizer.transform([describe(entity) for entity in all_entities]))
        embeddings = dict(zip(all_entities, values))
        features.append((
            np.stack(reference[column].map(embeddings)),
            np.stack(heldout[column].map(embeddings)),
        ))
    return [np.concatenate(parts, axis=1) for parts in zip(*features)]


def score_endpoint(reference, heldout, fps):
    reference = reference.sort_values("pair_id").copy()
    heldout = heldout.sort_values("pair_id").copy()
    for frame in (reference, heldout):
        frame["pair_key"] = list(zip(frame["protein_sequence"], frame["ligand_inchikey"]))

    def similarity(left, right):
        return DataStructs.TanimotoSimilarity(fps[left.ligand_smiles], fps[right.ligand_smiles])

    scores = score_pairs(reference, heldout, "protein_sequence", similarity)
    scores = scores.rename(columns={
        "baseline_estimate": "same_protein_mean",
        "neighbor_estimate": "tanimoto_neighbors",
    })
    test = heldout[["pair_id", "uniprot_id", "absolute_error", "ligand_smiles"]].merge(
        scores.drop(columns=["uniprot_id", "absolute_error"]), how="left", on="pair_id"
    )
    train_x, test_x = frozen_embeddings(reference, heldout, fps)
    model = make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(64, 32), alpha=0.01, max_iter=400,
                     early_stopping=True, validation_fraction=0.15,
                     n_iter_no_change=20, random_state=SEED),
    )
    model.fit(train_x, reference["absolute_error"])
    test["mlp"] = model.predict(test_x).clip(min=0)
    test["eligible"] = test["same_protein_mean"].notna()
    test["global_mean"] = reference["absolute_error"].mean()
    test["neighbors_global_fallback"] = test["tanimoto_neighbors"].fillna(test["global_mean"])
    test["neighbors_mlp_fallback"] = test["tanimoto_neighbors"].fillna(test["mlp"])
    test["mean_global_fallback"] = test["same_protein_mean"].fillna(test["global_mean"])
    return test


def evaluate(endpoint, subset, frame, rankings):
    if frame.empty:
        return []
    rows = []
    for method in rankings:
        ranked = frame.sort_values([method, "pair_id"])
        varied = frame[method].nunique() > 1
        rho = spearmanr(frame[method], frame["absolute_error"]).statistic if varied and len(frame) > 1 else np.nan
        error_mae = (frame[method] - frame["absolute_error"]).abs().mean()
        for coverage in COVERAGES:
            count = math.ceil(round(len(frame) * coverage, 10))
            # If every score is tied, a uniform tie break has expected MAE equal to the full-set MAE.
            retained_mae = ranked["absolute_error"].iloc[:count].mean() if varied else frame["absolute_error"].mean()
            rows.append({
                "endpoint": endpoint, "subset": subset, "ranking": method,
                "coverage": coverage, "pairs": len(frame), "retained": count,
                "boltz_or_chemltf_mae": retained_mae, "error_prediction_mae": error_mae,
                "spearman": rho,
            })
    return rows


def protein_bootstrap(eligible, repetitions=3000):
    ordered = eligible.sort_values("pair_id").reset_index(drop=True)
    clusters = list(ordered.groupby("uniprot_id").indices.values())
    errors = ordered["absolute_error"].to_numpy()
    first = ordered["same_protein_mean"].to_numpy()
    second = ordered["tanimoto_neighbors"].to_numpy()

    def difference(indices):
        n = math.ceil(len(indices) / 4)
        first_order = np.lexsort((indices, first[indices]))[:n]
        second_order = np.lexsort((indices, second[indices]))[:n]
        return errors[indices[first_order]].mean() - errors[indices[second_order]].mean()

    rng = np.random.default_rng(SEED)
    draws = np.array([
        difference(np.concatenate([clusters[i] for i in rng.integers(len(clusters), size=len(clusters))]))
        for _ in range(repetitions)
    ])
    low, high = np.quantile(draws, [0.025, 0.975])
    return {
        "observed_improvement": difference(np.arange(len(ordered))),
        "ci95_percentile": [float(low), float(high)],
        "protein_clusters": len(clusters),
        "repetitions": repetitions,
        "seed": SEED,
    }


def save_figure(curves):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for axis, endpoint in zip(axes, ("pIC50", "pKd")):
        data = curves[curves["endpoint"].eq(endpoint) & curves["subset"].eq("common_eligible")]
        for key, group in data.groupby("ranking", sort=False):
            axis.plot(group["coverage"] * 100, group["boltz_or_chemltf_mae"],
                      marker="o", markevery=4, linewidth=2, label=LABELS[key])
        axis.set_title(f"{endpoint} · {int(data.iloc[0]['pairs'])} eligible pairs")
        axis.set(xlabel="Most confident pairs retained (%)", ylabel="Observed affinity MAE")
        axis.grid(alpha=0.25)
        axis.legend(frameon=False, fontsize=8)
    fig.savefig(OUTPUT / "risk_coverage.png", dpi=180)
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows, bootstrap, counts = [], {}, {}
    for endpoint, (reference, heldout) in main_splits().items():
        smiles = pd.concat([reference["ligand_smiles"], heldout["ligand_smiles"]]).unique()
        fps = fingerprints(smiles)
        test = score_endpoint(reference, heldout, fps)
        eligible = test[test["eligible"]]
        ineligible = test[~test["eligible"]]
        counts[endpoint] = {"references": len(reference), "heldout": len(test), "eligible": len(eligible)}
        bootstrap[endpoint] = protein_bootstrap(eligible)
        rows.extend(evaluate(endpoint, "common_eligible", eligible, RANKERS))
        rows.extend(evaluate(endpoint, "ineligible", ineligible, ["global_mean", "mlp"]))
        rows.extend(evaluate(endpoint, "all_heldout", test, [
            "mean_global_fallback", "neighbors_global_fallback", "neighbors_mlp_fallback", "mlp",
        ]))
        scaffolds = {sm: scaffold(sm) for sm in smiles}
        known = set(reference["ligand_smiles"].map(scaffolds))
        test["scaffold"] = test["ligand_smiles"].map(scaffolds)
        test["unseen_scaffold"] = test["scaffold"].ne("") & ~test["scaffold"].isin(known)
        unseen = test[test["unseen_scaffold"]]
        counts[endpoint]["unseen_scaffold"] = len(unseen)
        counts[endpoint]["unseen_scaffold_eligible"] = int(unseen["eligible"].sum())
        rows.extend(evaluate(endpoint, "unseen_scaffold_eligible", unseen[unseen["eligible"]], RANKERS))
        rows.extend(evaluate(endpoint, "unseen_scaffold_all", unseen, [
            "mean_global_fallback", "neighbors_global_fallback", "neighbors_mlp_fallback", "mlp",
        ]))
        test.drop(columns=["ligand_smiles", "scaffold"]).to_csv(OUTPUT / f"{endpoint.lower()}_scores.csv", index=False)

        if endpoint == "pIC50":
            cutoff = "2026-01-01"
            ref_earlier = reference[reference["bindingdb_dates_added"].map(
                lambda dates: max(dates.split("|")) < cutoff
            )]
            test_newer = heldout[heldout["bindingdb_dates_added"].map(
                lambda dates: min(dates.split("|")) >= cutoff
            )]
            temporal = score_endpoint(ref_earlier, test_newer, fps)
            temporal_eligible = temporal[temporal["eligible"]]
            counts[endpoint]["temporal"] = {
                "cutoff": cutoff, "references": len(ref_earlier),
                "heldout": len(temporal), "eligible": len(temporal_eligible),
            }
            rows.extend(evaluate(endpoint, "newer_records_eligible", temporal_eligible, RANKERS))
            rows.extend(evaluate(endpoint, "newer_records_all", temporal, [
                "mean_global_fallback", "neighbors_global_fallback", "neighbors_mlp_fallback", "mlp",
            ]))
            temporal.drop(columns="ligand_smiles").to_csv(OUTPUT / "pic50_newer_records_scores.csv", index=False)

    curves = pd.DataFrame(rows)
    curves.to_csv(OUTPUT / "risk_coverage.csv", index=False, float_format="%.8g")
    (OUTPUT / "bootstrap_and_counts.json").write_text(
        json.dumps({"counts": counts, "bootstrap": bootstrap}, indent=2) + "\n"
    )
    save_figure(curves)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
