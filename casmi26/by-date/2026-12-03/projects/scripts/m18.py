import hashlib
import json
import pickle
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch

root = Path('/kaggle/input')
torch.set_num_threads(2)
torch.manual_seed(18)
assert torch.cuda.device_count()==2
wheel = next(p for p in root.rglob('rdkit-2026.3.3-*.whl') if 'cp313' in p.name)
state = next(root.rglob('fiora_OS_v1.0.0_state.pt'))
asset = state.parent.parent
with state.open('rb') as f:
    assert hashlib.file_digest(f,'sha256').hexdigest()=='83221e187991f116a8aed1bf272dd656cf31721a177dcbb0239f414c8df31a0e'
wheels = [str(p) for p in (asset/'wheels').glob('*.whl') if 'none-any' in p.name]
subprocess.run([sys.executable,'-m','pip','install','-q','--no-index','--no-deps',str(wheel),*wheels],
               check=True,capture_output=True)
sys.path.insert(0,str(asset/'source'))
import fiora.visualization
name = 'fiora.visualization.spectrum_visualizer'
sys.modules[name] = types.ModuleType(name)
if __import__('importlib.util').util.find_spec('dill') is None:
    sys.modules['dill'] = pickle
from rdkit import rdBase,RDLogger
from torch_geometric.data import Batch
from fiora.GNN.Losses import GraphwiseKLLoss
from fiora.GNN.SpectralTrainer import SpectralTrainer
RDLogger.DisableLog('rdApp.*')
assert rdBase.rdkitVersion=='2026.03.3'
exec(SOURCE)
predictor = FioraSpectrumPredictor(state.parent,'cuda:0')
model = predictor.model
split = json.loads(next(root.rglob('val_split_v2.json')).read_text())
held = set().union(*(split[n] for n in ('np_examples','coconut','excluded_aliases')))
train = next(p for p in root.rglob('train.parquet') if 'mass-spectra' in str(p).lower())
cols = ['inchikey14','normalized_smiles','adduct','ms2_mzs','ms2_normalized_intensities','collision_energy_ev']
adducts = ['[M+H]+','[M-H]-']
frame = pd.read_parquet(train,columns=cols,filters=[('ingest_lib','=','enveda-180'),('adduct','in',adducts)])
frame = frame[~frame.inchikey14.isin(held)]
population = frame.inchikey14.nunique()
seen = set()
groups = []
errors = []
for adduct in adducts:
    examples = []
    group = frame[frame.adduct.eq(adduct)].sample(frac=1,random_state=18)
    for r in group.itertuples(index=False):
        if r.inchikey14 in seen or not isinstance(r.normalized_smiles,str):
            continue
        try:
            ce = np.asarray(r.collision_energy_ev if r.collision_energy_ev is not None else [],float).reshape(-1)
            ce = ce[np.isfinite(ce)&(ce>1)&(ce<=100)]
            if not len(ce):
                continue
            mz,it = np.asarray(r.ms2_mzs,float),np.asarray(r.ms2_normalized_intensities,float)
            ok = np.isfinite(mz)&np.isfinite(it)&(mz>0)&(it>0)
            if ok.sum()<3:
                continue
            mol = predictor.metabolite(r.normalized_smiles)
            mol.create_molecular_structure_graph()
            mol.compute_graph_attributes(predictor.node,predictor.bond)
            mol.add_metadata(dict(name=str(r.inchikey14),collision_energy=float(ce.mean()),
                                  instrument='HCD',precursor_mode=adduct),predictor.setup,predictor.rt)
            mol.fragment_MOL(depth=1)
            mol.match_fragments_to_peaks(mz[ok].tolist(),it[ok].tolist(),tolerance=15e-6)
            label = mol.compiled_probsALL
            if not torch.isfinite(label).all() or not (label.sum()>0):
                continue
            examples.append(mol.as_geometric_data(with_labels=True))
            seen.add(r.inchikey14)
            if len(examples)==100:
                break
        except Exception as exc:
            if len(errors)<4:
                errors.append(f'{type(exc).__name__}:{exc}')
    groups.append(examples)
assert all(len(g)==100 for g in groups), (list(map(len,groups)),errors)
assert not seen.intersection(held)
batches = [(Batch.from_data_list(groups[0][i:i+2]).to('cuda:0'),
            Batch.from_data_list(groups[1][i:i+2]).to('cuda:1')) for i in range(0,100,2)]
criterion = GraphwiseKLLoss(reduction='mean')
optim = torch.optim.AdamW(model.parameters(),lr=1e-4)


def objective(pair):
    replicas = torch.nn.parallel.replicate(model,[0,1])
    outputs = torch.nn.parallel.parallel_apply(replicas,[(b,) for b in pair],devices=[0,1])
    losses = [criterion(o['fragment_probs'],b.compiled_probsALL,segment_ptr=o['segment_ptr'])
              for o,b in zip(outputs,pair)]
    return (losses[0]+losses[1].to('cuda:0'))*.5


model.eval()
with torch.no_grad():
    first = objective(batches[0]).item()
model.train()
start = time.perf_counter()
for pair in batches:
    optim.zero_grad(set_to_none=True)
    loss = objective(pair)
    assert torch.isfinite(loss)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optim.step()
for dev in (0,1):
    torch.cuda.synchronize(dev)
rate = 200/(time.perf_counter()-start)
model.eval()
with torch.no_grad():
    last = objective(batches[0]).item()
assert np.isfinite([first,last]).all() and last<first,(first,last)
print(f'M18|FIORA_FT_PREFLIGHT|n_compiled_pos=100|n_compiled_neg=100|loss1={first:.8f}|loss50={last:.8f}'
      f'|mol_per_sec={rate:.6f}|proj_1epoch_min={population/rate/60:.3f}|epoch_n={population}'
      '|loss_probe=fixed_batch|instrument_token=HCD',flush=True)
