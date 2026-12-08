"""Run single-sequence Boltz-2 affinity inference; retain affinity JSON and logs."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue
from threading import Event

base = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('--gpus', default='0,1,2,3,5')
ap.add_argument('--boltz', default='boltz')
ap.add_argument('--input', type=Path, default=base.parent / 'data/boltz2_pic50_predictions.csv')
ap.add_argument('--output-dir', type=Path, default=base.parent / 'boltz_run')
ap.add_argument('--collect-only', action='store_true')
ap.add_argument('--retry-failed', action='store_true')
args = ap.parse_args()
input_path = args.input.resolve()
boltz_executable = str(Path(args.boltz).resolve()) if os.sep in args.boltz else args.boltz
args.output_dir.mkdir(parents=True, exist_ok=True)
os.chdir(args.output_dir)
gpus = args.gpus.split(',')
if len(set(gpus)) != len(gpus) or not all(x.isdigit() for x in gpus):
    ap.error('Expected unique GPU indices')
for name in ('scores','logs','failed','work'):
    Path(name).mkdir(exist_ok=True)
lock = open('run.lock','a')
try:
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit('Another launcher is running in this folder.')
with input_path.open(newline='') as f:
    generated_columns = {'affinity_pred_value', 'abs_error_pIC50', 'status'}
    rows = [
        {key: value for key, value in row.items() if key not in generated_columns}
        for row in csv.DictReader(f)
    ]
if len(rows)!=5000 or len({r['pair_id'] for r in rows})!=5000:
    raise SystemExit('Expected 5000 unique pair IDs.')
if not all(re.fullmatch('pair_[0-9a-f]+', r['pair_id']) for r in rows):
    raise SystemExit('Unexpected pair ID format.')
fingerprint = hashlib.sha256(input_path.read_bytes()).hexdigest()
stamp = Path('dataset.sha256')
if stamp.exists() and stamp.read_text()!=fingerprint:
    raise SystemExit('Input changed since previous run. Use a fresh directory.')
stamp.write_text(fingerprint)
def score_file(i):
    return Path('scores')/(i+'.json')
def marker(i):
    return Path('failed')/i
def collect():
    dest=Path('predictions.csv')
    tmp=dest.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys([*rows[0], 'boltz2_pred_pIC50', 'affinity_pred_value', 'abs_error_pIC50', 'status'])))
        writer.writeheader()
        for row in rows:
            r=row.copy()
            r['boltz2_pred_pIC50'] = ''
            i=r['pair_id']
            if score_file(i).exists():
                raw=float(json.loads(score_file(i).read_text())['affinity_pred_value'])
                pred=6-raw
                r.update(affinity_pred_value=raw,boltz2_pred_pIC50=pred,abs_error_pIC50=abs(pred-float(r['measured_pIC50'])),status='ok')
            else:
                r['status']='failed' if marker(i).exists() else 'pending'
            writer.writerow(r)
    tmp.replace(dest)

def predict(r,gpu):
    i=r['pair_id']
    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=gpu)
    with tempfile.TemporaryDirectory(dir='work',prefix=i+'_') as temp:
        folder=Path(temp)
        inp=folder/(i+'.yaml')
        inp.write_text(json.dumps({'version':1,'sequences':[{'protein':{'id':'A','sequence':r['protein_sequence'],'msa':'empty'}},{'ligand':{'id':'B','smiles':r['ligand_smiles']}}],'properties':[{'affinity':{'binder':'B'}}]}))
        with (Path('logs')/(i+'.log')).open('a') as log:
            result=subprocess.run([boltz_executable,'predict',str(inp),'--model','boltz2','--out_dir',str(folder/'out')],env=env,stdout=log,stderr=subprocess.STDOUT)
        files=list(folder.rglob('affinity_'+i+'.json'))
        try:
            if result.returncode or len(files)!=1:
                raise ValueError(f'exit={result.returncode}, affinity files={len(files)}')
            data=files[0].read_bytes()
            if not math.isfinite(float(json.loads(data)['affinity_pred_value'])):
                raise ValueError('nonfinite affinity')
        except (ValueError,KeyError,TypeError) as err:
            marker(i).write_text(str(err))
            print('FAILED',gpu,i,err,flush=True)
            return False
        path=score_file(i)
        tmp=path.with_suffix('.tmp')
        tmp.write_bytes(data)
        tmp.replace(path)
        marker(i).unlink(missing_ok=True)
        print('OK',gpu,i,flush=True)
        return True

if args.collect_only:
    collect()
    raise SystemExit()
if not shutil.which(boltz_executable):
    raise SystemExit(f'Boltz executable missing: {args.boltz}')
subprocess.run([boltz_executable,'predict','--help'],stdout=subprocess.DEVNULL,check=True)
jobs=Queue()
for r in rows:
    i=r['pair_id']
    if not score_file(i).exists() and (args.retry_failed or not marker(i).exists()):
        jobs.put(r)
print(f'{len(rows)} total | {jobs.qsize()} queued | GPUs {args.gpus}',flush=True)
stop=Event()
def worker(gpu):
    streak=0
    while not stop.is_set():
        try:
            r=jobs.get_nowait()
        except Empty:
            return
        streak=0 if predict(r,gpu) else streak+1
        if streak>=5:
            print('PAUSED after five consecutive failures on GPU',gpu,'Check logs before resuming.',flush=True)
            stop.set()
with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
    list(pool.map(worker,gpus))
collect()
print('Saved predictions.csv',flush=True)
