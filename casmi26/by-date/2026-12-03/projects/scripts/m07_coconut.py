"""Measure score-key coverage of the new COCONUT bank against the anchor."""
import concurrent.futures
import multiprocessing
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


class DataOnly(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"Unexpected object {module}.{name}")


def lookup(entry):
    standard, smiles, neutral = entry
    key = chem.score_key(smiles)
    if not key:
        return 'invalid', None
    if key in pool_keys:
        return 'pool', key
    # Tautomers have identical elemental composition and neutral exact mass.
    # Both sources use RDKit exact mass. Keep a 20 microdalton rounding allowance
    # inside the requested 5 ppm window before the more expensive identity join.
    tol = min(neutral * 5e-6, 2e-5)
    lo = np.searchsorted(vt_mass, neutral-tol, 'left')
    hi = np.searchsorted(vt_mass, neutral+tol, 'right')
    for idx in range(int(lo), int(hi)):
        start, stop = int(vt_off[idx]), int(vt_off[idx+1])
        candidate = bytes(vt_smi[start:stop]).decode('ascii')
        if candidate == smiles or chem.score_key(candidate) == key:
            return 'vt', key
    return 'new', key


ROOT = Path('/kaggle/input')
tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
wheel = next(p for p in ROOT.rglob('rdkit-2026.3.3-*.whl') if tag in p.name)
subprocess.run([sys.executable,'-m','pip','install','-q','--no-index','--no-deps',str(wheel)],check=True)
code = next(p for p in ROOT.rglob('chem.py') if 'casmi26-v3-models' in p.parts)
sys.path.insert(0, str(code.parent.parent))
from casmi import chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
np.seterr(all='raise')
bank = next(ROOT.rglob('coco_meta.pkl')).parent
with (bank/'coco_meta.pkl').open('rb') as stream:
    data = DataOnly(stream).load()
with_bank_mass = np.load(bank/'coco_mass.npy',mmap_mode='r')
vt = next(p.parent for p in ROOT.rglob('vt_mass.npy') if 'casmi26-vt0' in p.parts)
vt_mass, vt_off, vt_smi = [np.load(vt/f'vt_{kind}.npy',mmap_mode='r') for kind in ('mass','off','smiles')]
pool = next(p for p in ROOT.rglob('pool_meta.parquet') if 'casmi26-v2-pool' in p.parts)
pool_keys = set(pq.read_table(pool,columns=['key'])['key'].to_pylist())
entries = [(k,s,float(m)) for k,s,m in zip(data['keys'],data['smiles'],with_bank_mass) if k not in pool_keys]
assert len(entries) == 47279
print(f'COCONUT input {len(entries):,} standard keys outside pool; verifying scorer identities',flush=True)
started = time.monotonic()
new, existing, invalid = set(), set(), 0
counts = {'pool':0,'vt':0,'new':0}
max_workers = min(4,len(__import__('os').sched_getaffinity(0)))
with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers,mp_context=multiprocessing.get_context('fork')) as executor:
    for i,(state,key) in enumerate(executor.map(lookup,entries,chunksize=32),1):
        if state == 'invalid':
            invalid += 1
        else:
            counts[state] += 1
            (new if state == 'new' else existing).add(key)
        if i % 5000 == 0:
            print(f'Coverage {i}/{len(entries)}, elapsed {time.monotonic()-started:.1f}s',flush=True)
novel = new-existing
print(f'COVERAGE scorer_keys_new={len(novel)} rows_by_result={counts} invalid={invalid} elapsed_s={time.monotonic()-started:.2f}',flush=True)
Path('/kaggle/working/coco_extra_keys.txt').write_text('\n'.join(sorted(novel))+'\n')
