"""Run from the CheMLT-F repository using its Python environment."""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from scipy.spatial.distance import cdist
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

import numpy as np
import torch

repo = Path.cwd()
sys.path.insert(0, str(repo))
from run_chemltf_bindingdb import CheMLTF, encode_batch, tokenizer_from_bpe, load_file

out = repo / 'qb5000' / 'euclidean_tanimoto'
mol_dir = repo / "Pre-Training/PubchemModelDeberta"
pro_dir = repo / "Pre-Training/ProteinModelDeb"


def distances(vectors):
    if not np.isfinite(vectors).all():
        raise ValueError("Nonfinite embedding")
    scores = []
    for start in range(0, len(vectors), 256):
        batch = vectors[start:start + 256]
        d = cdist(batch, vectors, metric="euclidean")
        idx = np.arange(len(batch))
        d[idx, start + idx] = np.inf
        scores.extend(np.partition(d, 4, axis=1)[:, :5].mean(axis=1))
    return np.array(scores)


def tanimoto_scores(ids, inputs):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    fps, valid = [], []
    for i, key in enumerate(ids):
        mol = Chem.MolFromSmiles(inputs[key])
        if mol is not None and mol.GetNumAtoms():
            fps.append(generator.GetFingerprint(mol))
            valid.append(i)
    scores = np.full(len(ids), np.nan)
    if len(valid) < 6:
        raise ValueError("Need six valid molecules")
    for j, i in enumerate(valid):
        d = 1 - np.array(DataStructs.BulkTanimotoSimilarity(fps[j], fps))
        d[j] = np.inf
        scores[i] = np.partition(d, 4)[:5].mean()
    return scores


def write(name, records):
    with (out / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    out.mkdir(parents=True, exist_ok=True)
    with (out.parent / "chemltf_predictions.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["pair_id"] for r in rows}) == 5000
    mt, pt = map(tokenizer_from_bpe, (mol_dir, pro_dir))
    model = CheMLTF(mol_dir, pro_dir)
    model.load_state_dict(load_file(str(repo / "Models/Stratified_CheMLT-F/model.safetensors")), strict=True)
    model.cuda().eval()
    maps = {}
    for kind, key in [('protein', 'protein_sequence'), ('molecule', 'ligand_inchikey')]:
        inputs = {}
        errors = defaultdict(list)
        for r in rows:
            obj = r[key]
            inputs.setdefault(obj, obj if kind == 'protein' else r['smile'])
            err = abs(float(r['predicted_davis_raw']) - float(r['pKd_median']))
            assert math.isfinite(err)
            errors[obj].append(err)
        ids = sorted(inputs)
        vectors = []
        with torch.inference_mode():
            for i in range(0, len(ids), 4):
                items = [inputs[k] for k in ids[i:i+4]]
                if kind == 'molecule':
                    t = mt(items, padding='max_length', truncation=True, max_length=512, return_tensors='pt')
                    v = model.encoder1(input_ids=t.input_ids.cuda(), attention_mask=t.attention_mask.cuda()).last_hidden_state[:,0]
                else:
                    t = encode_batch(['C'] * len(items), items, mt, pt)
                    halves = []
                    for n in ['2','3']:
                        mask = t['attention_mask'+n].cuda()
                        h = model.encoder2(input_ids=t['input_ids'+n].cuda(), attention_mask=mask).last_hidden_state[:,0]
                        halves.append(torch.where(mask.any(1, keepdim=True), h, 0.0))
                    v = torch.cat(halves, dim=1)
                vectors.append(v.float().cpu().numpy())
                if i % 100 == 0:
                    print(kind, i+len(items), '/', len(ids), flush=True)
        scores = distances(np.concatenate(vectors))
        metrics = {kind+'_euclidean':scores}
        if kind == 'molecule':
            metrics['molecule_tanimoto'] = tanimoto_scores(ids, inputs)
        for name, values in metrics.items():
            maps[name] = dict(zip(ids, values))
            summary = [{key:k,'sparsity':v,'n_partners':len(errors[k]),'mae':np.mean(errors[k])} for k,v in zip(ids,values)]
            write(name+'.csv', summary)
            from scipy.stats import spearmanr
            for minimum in (1,5):
                sub = [r for r in summary if np.isfinite(r['sparsity']) and r['n_partners'] >= minimum]
                rho = spearmanr([r['sparsity'] for r in sub],[r['mae'] for r in sub])[0]
                print(f'{name} | partners >= {minimum} | n={len(sub)} | rho={rho:.4f}',flush=True)
    records = []
    for r in rows:
        rec = {'pair_id':r['pair_id'],'abs_error_pKd':abs(float(r['predicted_davis_raw'])-float(r['pKd_median']))}
        for name, mapping in maps.items():
            key = 'protein_sequence' if name.startswith('protein') else 'ligand_inchikey'
            rec[name] = mapping[r[key]]
        records.append(rec)
    write('pair_sparsity.csv',records)

if __name__ == '__main__':
    main()
