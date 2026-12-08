"""Reproduce the held-out pIC50 confidence-ranking benchmarks."""
import argparse
import csv
import math
from pathlib import Path

import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]


def fingerprints(smiles_values):
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True
    )
    result = {}
    for smiles in smiles_values:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError(f"Invalid SMILES: {smiles}")
        result[smiles] = generator.GetFingerprint(molecule)
    return result


def protein_kmers(sequence):
    return {sequence[index:index + 3] for index in range(len(sequence) - 2)}


def jaccard(left, right):
    return len(left & right) / len(left | right)


def score_pairs(reference, held_out, group_column, similarity):
    reference_groups = dict(tuple(reference.groupby(group_column)))
    scores = []
    for pair in held_out.itertuples(index=False):
        candidates = reference_groups.get(getattr(pair, group_column))
        if candidates is None:
            continue
        candidates = candidates[candidates["pair_key"] != pair.pair_key]
        if len(candidates) < 3:
            continue
        candidates = list(candidates.itertuples(index=False))
        nearest = sorted(candidates, key=lambda candidate: -similarity(pair, candidate))[:5]
        scores.append({
            "pair_id": pair.pair_id,
            "uniprot_id": pair.uniprot_id,
            "reference_count": len(candidates),
            "absolute_error": pair.absolute_error,
            "baseline_estimate": sum(row.absolute_error for row in candidates) / len(candidates),
            "neighbor_estimate": sum(row.absolute_error for row in nearest) / len(nearest),
        })
    return pd.DataFrame(scores, columns=[
        "pair_id", "uniprot_id", "reference_count", "absolute_error",
        "baseline_estimate", "neighbor_estimate",
    ])


def summarize(direction, scores, held_out_count):
    retained_count = math.ceil(len(scores) / 4)
    for method in ("baseline_estimate", "neighbor_estimate"):
        best = scores.sort_values([method, "pair_id"]).head(retained_count)
        correlation = spearmanr(scores[method], scores["absolute_error"]).statistic if len(scores) >= 2 else math.nan
        yield {
            "endpoint": "pIC50",
            "direction": direction,
            "ranking": method,
            "held_out_successful": held_out_count,
            "eligible": len(scores),
            "mae_all_eligible": round(scores["absolute_error"].mean(), 6),
            "retained_at_25pct": retained_count,
            "mae_at_25pct": round(best["absolute_error"].mean(), 6),
            "spearman": round(correlation, 6),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/boltz2_pic50_predictions.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    pairs = pd.read_csv(args.input)
    successful = pairs.loc[pairs["status"].eq("ok")].copy()
    successful["absolute_error"] = (
        successful["boltz2_pred_pIC50"] - successful["measured_pIC50"]
    ).abs()
    successful["pair_key"] = list(zip(successful["protein_sequence"], successful["ligand_inchikey"]))
    reference = successful[successful["selection_group"].eq("multi_target")].sort_values("pair_id")
    held_out = successful[successful["selection_group"].eq("category_random")]
    molecules = fingerprints(successful["ligand_smiles"].unique())
    proteins = {sequence: protein_kmers(sequence) for sequence in successful["protein_sequence"].unique()}

    def molecule_similarity(left, right):
        return DataStructs.TanimotoSimilarity(molecules[left.ligand_smiles], molecules[right.ligand_smiles])

    def protein_similarity(left, right):
        return jaccard(proteins[left.protein_sequence], proteins[right.protein_sequence])

    experiments = (
        ("same_protein", "protein_sequence", molecule_similarity),
        ("same_molecule", "ligand_inchikey", protein_similarity),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for direction, group_column, similarity in experiments:
        scores = score_pairs(reference, held_out, group_column, similarity)
        scores.to_csv(args.output_dir / f"{direction}_scores.csv", index=False)
        summary.extend(summarize(direction, scores, len(held_out)))

    with (args.output_dir / "held_out_summary.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
