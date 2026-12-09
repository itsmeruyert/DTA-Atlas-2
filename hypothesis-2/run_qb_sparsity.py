"""Run from the CheMLT-F repository using its Python environment."""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

repo = Path.cwd()
sys.path.insert(0, str(repo))
from run_chemltf_bindingdb import CheMLTF, encode_batch, tokenizer_from_bpe, load_file

out = repo / "qb5000"
mol_dir = repo / "Pre-Training/PubchemModelDeberta"
pro_dir = repo / "Pre-Training/ProteinModelDeb"


def distances(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Invalid embedding norm")
    unit = vectors / norms
    scores = []
    for start in range(0, len(unit), 256):
        batch = unit[start:start + 256]
        d = np.clip(1 - batch @ unit.T, 0, 2)
        idx = np.arange(len(batch))
        d[idx, start + idx] = np.inf
        scores.extend(np.partition(d, 4, axis=1)[:, :5].mean(axis=1))
    return np.array(scores)


def write(name, records):
    with (out / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    with (out / "chemltf_predictions.csv").open() as f:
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
        maps[kind] = dict(zip(ids, scores))
        summary = [{key:k,'sparsity':s,'n_partners':len(errors[k]),'mae':np.mean(errors[k])} for k,s in zip(ids,scores)]
        write(kind+'_sparsity.csv', summary)
        from scipy.stats import spearmanr
        for minimum in (1,5):
            subset = [r for r in summary if r['n_partners'] >= minimum]
            rho = spearmanr([r['sparsity'] for r in subset],[r['mae'] for r in subset])[0]
            print(f'{kind} | partners >= {minimum} | n={len(subset)} | Spearman rho={rho:.4f}',flush=True)
    write('pair_sparsity.csv',[{'pair_id':r['pair_id'],'protein_sparsity':maps['protein'][r['protein_sequence']],'molecule_sparsity':maps['molecule'][r['ligand_inchikey']],'abs_error_pKd':abs(float(r['predicted_davis_raw'])-float(r['pKd_median']))} for r in rows])

if __name__ == '__main__':
    main()
