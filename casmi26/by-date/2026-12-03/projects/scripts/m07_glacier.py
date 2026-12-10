"""Paired positive-mode GLACIER benchmark using pinned simulator assets."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

root = Path('/kaggle/input')
work = Path('/kaggle/working')
started = time.monotonic()
tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
wheel = next(p for p in root.rglob('rdkit-2026.3.3-*.whl') if tag in p.name)
subprocess.run([sys.executable,'-m','pip','install','-q','--no-index','--no-deps',str(wheel)],check=True)
code = next(p for p in root.rglob('fpnet.py') if 'casmi26-v3-models' in p.parts)
sys.path.insert(0,str(code.parent.parent))
from casmi import chem, fpnet
from casmi.spectra import merge_spectra
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
torch.set_num_threads(1)
gl = next(p.parent for p in root.rglob('gl_runner.py') if 'casmi26-glacier' in p.parts)
manifest = json.loads((gl/'MANIFEST.json').read_text())
assert manifest['ckpt_source_sha256']=='5a47cecca707d3abd5a49c7dbac99d100aa2a586d5d4f848f1e8e35140d7db11'
assert hashlib.sha256((gl/'ckpt/glacier.pt').read_bytes()).hexdigest()==manifest['files']['ckpt/glacier.pt']['sha256']
ice = next(p.parent for p in root.rglob('ice_runner.py') if 'casmi26-iceberg' in p.parts)
site = work/'gl_site'
wheel_dir = work/'gl_wheels'
wheel_dir.mkdir(exist_ok=True)
bundled = sorted((ice/'wheels').glob('*.whl*'))
wheels = []
for p in bundled:
    if p.name.startswith('rdkit'):
        continue
    dest = wheel_dir/p.name.removesuffix('.ice')
    shutil.copyfile(p,dest)
    wheels.append(str(dest))
wheels.append(str(next(p for p in root.rglob('rdkit-2025.3.6-*.whl') if tag in p.name)))
subprocess.run([sys.executable,'-m','pip','install','-q','--no-index','--no-deps','--no-compile','--target',str(site),*wheels],check=True)
(site/'.ice_site_ok').write_text('\n'.join(p.name for p in bundled))
parquet = next(p for p in root.rglob('train.parquet') if 'mass-spectra' in str(p).lower())
cols=['inchikey14','normalized_smiles','ingest_lib','adduct','precursor_mz','ms2_mzs',
      'ms2_normalized_intensities','collision_energy_ev','collision_energy_orig',
      'collision_energy_orig_units','instrument_type']
train=pd.read_parquet(parquet,columns=cols,filters=[('ingest_lib','=','enveda-np-examples'),('adduct','=','[M+H]+')])
vt=next(p.parent for p in root.rglob('vt_mass.npy') if 'casmi26-vt0' in p.parts)
vm,off,data=[np.load(vt/f'vt_{n}.npy',mmap_mode='r') for n in ('mass','off','smiles')]
prior=np.load(next(root.rglob('vt_lp_e1.npy')),mmap_mode='r')
bits=np.load(next(p for p in root.rglob('fp_bits.npy') if 'casmi26-v2-pool' in p.parts))
models=code.parent.parent.parent
fold0=next(root.rglob('fpnet_fold0.pt'))
assert np.array_equal(bits,np.load(fold0.parent/'fp_bits.npy'))
bank=fpnet.ModelBank([str(models/'fpnet_0.pt'),str(models/'fpnet_1.pt'),str(fold0)],device='cuda')


def zscore(val):
    val=np.asarray(val,dtype=float)
    return (val-val.mean())/max(val.std(),1e-8)


def item(mz,it,prec,ce,merged):
    p,i=fpnet.prep_peaks(mz,it,prec)
    return dict(mz=p,it=i,prec=prec,ce=ce if np.isfinite(ce) else 0.,
                ce_known=float(np.isfinite(ce)),adduct_ix=chem.adduct_index('[M+H]+'),
                n_merged=merged,mode=1.)


items=[]
base={}
for mid, group in train.groupby('inchikey14',sort=True):
    if time.monotonic()-started>120:
        break
    spectra=[]
    fp_items=[]
    peaks=[]
    ce_all=[]
    group=group.iloc[:4]
    truth=str(group.normalized_smiles.iloc[0])
    truth_key=chem.score_key(truth)
    if truth_key is None:
        continue
    for r in group.itertuples(index=False):
        a=np.asarray(r.ms2_mzs,float)
        b=np.asarray(r.ms2_normalized_intensities,float)
        e=np.asarray(r.collision_energy_ev if r.collision_energy_ev is not None else [],float).reshape(-1)
        e=e[np.isfinite(e)]
        prec=float(r.precursor_mz)
        if len(a)<3 or not np.isfinite(prec):
            continue
        c=float(e.mean()) if len(e) else np.nan
        spectra.append(dict(mz=a.tolist(),it=b.tolist(),prec=prec,adduct='[M+H]+',mode='positive',
                            instrument=str(r.instrument_type),ce_ev=e.tolist(),ce_orig=str(r.collision_energy_orig),
                            ce_units=str(r.collision_energy_orig_units)))
        fp_items.append(item(a,b,prec,c,1))
        peaks.append((a,b))
        ce_all.extend(e)
    if not spectra:
        continue
    precursor=float(np.median([s['prec'] for s in spectra]))
    center=precursor-1.007276
    lo,hi=np.searchsorted(vm,[center*(1-5e-6),center*(1+5e-6)])
    xs, ps, smis=[chem.raw_fingerprint(truth)],[0.],[truth]
    if xs[0] is None:
        continue
    seen={truth_key}
    for i in lo+np.argsort(-prior[lo:hi],kind='stable')[:80]:
        smi=bytes(data[int(off[i]):int(off[i+1])]).decode('ascii')
        k=chem.score_key(smi)
        if not k or k in seen:
            continue
        x=chem.raw_fingerprint(smi)
        if x is None:
            continue
        seen.add(k)
        xs.append(x)
        ps.append(float(prior[i]))
        smis.append(smi)
        if len(smis)==15:
            break
    if len(smis)!=15:
        continue
    ma,mi=merge_spectra(peaks)
    fp_items.append(item(ma,mi,precursor,float(np.mean(ce_all)) if ce_all else np.nan,len(spectra)))
    z=bank.logits_el(fp_items)[0]
    vec=.75*(z[:-1].mean(0)+z[-1])
    base[mid]=zscore(np.asarray(xs)[:,bits]@vec)+.25*np.asarray(ps)
    items.append(dict(mid=mid,cands=smis,spectra=spectra))

del bank
torch.cuda.empty_cache()
assert items
print(f'GLACIER paired positive candidate lists prepared={len(items)} candidates={15*len(items)}',flush=True)
inp,out=work/'m07_gl_in.json',work/'m07_gl_out.json'
inp.write_text(json.dumps(items,allow_nan=False))
t=time.monotonic()
budget=max(30,min(275,420-(t-started)))
subprocess.run([sys.executable,str(gl/'gl_runner.py'),str(gl),str(inp),str(out),'--device','cuda',
                '--budget',str(budget),'--site',str(site),'--wheels',str(ice/'wheels'),'--any-rdkit'],
               check=True,timeout=budget+30)
wall=time.monotonic()-t
scores=json.loads(out.read_text())
metrics={k:[] for k in ('FPNet+prior','GLACIER','.25','.50','.75','1.0')}
covered=0
for entry in items:
    mid=entry['mid']
    row=[scores.get(mid,{}).get(smi) for smi in entry['cands']]
    covered+=sum(isinstance(v,(float,int)) and np.isfinite(v) for v in row)
    if not all(isinstance(v,(float,int)) and np.isfinite(v) for v in row):
        continue
    gl_z=zscore(row)
    arms={'FPNet+prior':base[mid],'GLACIER':gl_z}
    arms.update({k:base[mid]+float(k)*gl_z for k in ('.25','.50','.75','1.0')})
    for k,v in arms.items():
        metrics[k].append(1+int(np.count_nonzero(v[1:]>=v[0])))
assert metrics['GLACIER'], 'No complete paired GLACIER pool'
table=[dict(arm=k,n=len(v),MRR25=float(np.mean(1/np.asarray(v))),top1=float(np.mean(np.asarray(v)==1)))
       for k,v in metrics.items()]
print(pd.DataFrame(table).to_string(index=False),flush=True)
print(f'GLACIER wall={wall:.2f}s covered={covered} ms_per_candidate={wall*1000/covered:.3f} projected_6000_s={wall*6000/covered:.1f}',flush=True)
print('Exploratory: MSG training-identity overlap and A/B fit membership not established; no unseen claim.',flush=True)
