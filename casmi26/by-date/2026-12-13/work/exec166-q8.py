import csv
import gc
import hashlib
import json
import math
import os
import sys
import time
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize

def enabled(sim, lib):
    return sim is not None and lib is not None and math.isfinite(sim) and math.isfinite(lib) and sim < .80 and lib < .825

def insert_r21(base, pool, identity):
    seen={identity(s) for s in base}
    novel=[]
    for s in pool:
        k=identity(s)
        if k and k not in seen:
            seen.add(k);novel.append(s)
        if len(novel)==3:break
    return (base[:20]+novel+base[20:])[:25],len(novel)

def r21_fixture():
    base=list(map(str,range(25)))
    a,n=insert_r21(base,['1','25','25','26','27','28'],lambda x:x)
    assert n==3 and a==base[:20]+['25','26','27','20','21']
    assert insert_r21(base[:12],['25','26','27'],lambda x:x)==(base[:12]+['25','26','27'],3)
    assert not enabled(.80,.10) and not enabled(.50,.85) and not enabled(None,.10)
    assert enabled(.50,.10)
r21_fixture()

def r21_run():
    t0=time.monotonic()
    assert rdBase.rdkitVersion=='2026.03.3',rdBase.rdkitVersion
    gc.collect()
    torch.cuda.empty_cache()
    root=Path('/kaggle/input')
    work=Path('/kaggle/working')
    def one(name,part):
        hits=[p for p in root.rglob(name) if part in p.parts]
        assert len(hits)==1,(name,part,hits)
        assert 'casmi26-attributed-v4g-reproduction-assets' in hits[0].parts or 'casmi26-fold-safe-fpnet' in hits[0].parts,hits
        return hits[0]
    comp=Path(str(globals().get('COMP','')))
    if not (comp/'test.parquet').is_file() or not (comp/'sample_submission.csv').is_file():
        options=[p.parent for p in root.rglob('sample_submission.csv') if 'enveda-casmi26-molecule-id-mass-spectra' in str(p).lower() and (p.parent/'test.parquet').is_file()]
        comp,=options
    assert comp.resolve().is_relative_to(root)
    submission=work/'submission.csv'
    def read(path):
        with path.open(newline='',encoding='utf-8-sig') as stream:
            d=csv.DictReader(stream);return d.fieldnames,list(d)
    fields,q6_rows=read(submission)
    sample_fields,sample=read(comp/'sample_submission.csv')
    assert fields==sample_fields and len(q6_rows)==len(sample)
    ids=[r['molecule_id'] for r in q6_rows]
    assert ids==[r['molecule_id'] for r in sample] and len(set(ids))==len(ids)
    pred,=[c for c in fields if c!='molecule_id']
    ev=work/'frozen_candidate_evidence.parquet'
    if not ev.is_file():ev=work/'pre_vt_state'/'frozen_candidate_evidence.parquet'
    evidence=pd.read_parquet(ev,columns=['molecule_id','library_max','processed'])
    evidence['molecule_id']=evidence.molecule_id.astype(str)
    # Q6 live derives direct similarity from processed evidence. Panel replays also export it as JSON.
    sim_file=work/'direct_lib_sim.json'
    live_sim=evidence.loc[evidence.processed].groupby('molecule_id').library_max.max().to_dict()
    sim=json.loads(sim_file.read_text()) if sim_file.is_file() else live_sim
    lib=evidence.groupby('molecule_id').library_max.max().to_dict()
    extra_lib=globals().get('LIB_MAX')
    if isinstance(extra_lib,dict):
        for k,v in extra_lib.items():lib[str(k)]=max(lib.get(str(k),0.),float(v))
    selected={q for q in ids if q in live_sim and enabled(sim.get(q),lib.get(q))}
    fold=one('fpnet_fold0.pt','casmi26-fold-safe-fpnet')
    with fold.open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()=='ddf6eaaa8e541a16e3f0357ed30f0346e529054f75d5619aedb6024dcb1bd7f0'
    pooldir=one('pool_meta.parquet','casmi26-v2-pool').parent
    code=one('fpnet.py','casmi26-v3-models').parent.parent
    sys.path.insert(0,str(code))
    from casmi import chem,fpnet
    print(f'Q8_ASSET_MAP|fold0={fold}|pool={pooldir}|test={comp/"test.parquet"}|sample={comp/"sample_submission.csv"}|sim={sim_file if sim_file.is_file() else "Q6_processed_evidence"}|evidence={ev}|submission={submission}',flush=True)
    pool=pd.read_parquet(pooldir/'pool_meta.parquet',columns=['key','mass'])
    keys=pool.key.to_numpy();mass=pool.mass.to_numpy()
    packed=np.load(pooldir/'pool_fp.npy',mmap_mode='r')
    bits=np.load(pooldir/'fp_bits.npy')
    assert np.array_equal(bits,np.load(fold.with_name('fp_bits.npy'))) and np.all(np.diff(mass)>=0)
    bank=fpnet.ModelBank([str(fold)],device='cpu')
    peaks=pd.read_parquet(comp/'test.parquet')
    plans={};items=[]
    for q,g in peaks.groupby('molecule_id',sort=True):
        q=str(q)
        if q not in selected:continue
        try:
            chosen=choose(g.itertuples(index=False),chem,fpnet)
        except (TypeError,ValueError,AttributeError,OverflowError) as e:
            print(f'Q8_SCAN_SKIP|q={q}|error={e}',flush=True)
            continue
        if not chosen:continue
        plans[q]=[dict(adduct=ad,mass=m,index=len(items)+i) for i,(ad,m,_) in enumerate(chosen)]
        items.extend(item for _,_,item in chosen)
    ranks={};wanted=set()
    if items:
        z=np.concatenate([bank.logits_el(items[i:i+32])[0] for i in range(0,len(items),32)])
        for q,plan in plans.items():
            _,rank=rank_query(plan,z[[s['index'] for s in plan]],mass,keys,packed,len(bits))
            ranks[q]=rank;wanted.update(rank)
    smiles={}
    if wanted:
        mapping=pd.read_parquet(pooldir/'pool_meta.parquet',columns=['key','smiles'],filters=[('key','in',sorted(wanted))])
        smiles=dict(zip(mapping.key,mapping.smiles))
        assert wanted<=smiles.keys()
    taut=rdMolStandardize.TautomerEnumerator()
    @lru_cache(None)
    def identity(s):
        mol=Chem.MolFromSmiles(s)
        if mol is None:return None
        return Chem.MolToInchiKey(taut.Canonicalize(mol))[:14] or None
    result=[];touched=inserted=0
    for r in q6_rows:
        q=r['molecule_id'];old=r[pred]
        sep=';' if ';' in old else ' '
        base=[s.strip() for s in old.split(sep) if s.strip()]
        assert 1<=len(base)<=25 and all(base),(q,len(base))
        if q in selected:
            new,n=insert_r21(base,(smiles[k] for k in ranks.get(q,[])),identity)
        else:
            new,n=base,0
        head=min(20,len(base))
        assert new[:head]==base[:head]
        value=sep.join(new) if n else old
        if q not in selected:assert value==old
        old_keys=[identity(s) for s in base]
        new_keys=[identity(s) for s in new]
        assert 1<=len(new)<=25 and all(new_keys),(q,new)
        if len(set(old_keys))==len(old_keys):assert len(set(new_keys))==len(new_keys),q
        touched+=bool(n);inserted+=n
        result.append({**r,pred:value})
    temp=submission.with_suffix('.r21.tmp')
    with temp.open('w',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(result)
    written_fields,written=read(temp)
    assert written_fields==sample_fields and written==result
    assert all(a[pred]==b[pred] for a,b in zip(q6_rows,written) if a['molecule_id'] not in selected)
    os.replace(temp,submission)
    print(f'SUB_Q8_R21_RECEIPT|total_mols={len(ids)}|eligible_lt80={len(selected)}|mols_with_novel={touched}|total_novel_inserted={inserted}|rank1_20_exact=True|ge80_byte_exact=True|rdkit_ver={rdBase.rdkitVersion}|dt_r21_s={time.monotonic()-t0:.3f}|peak_vram_mib={torch.cuda.max_memory_reserved()/2**20:.0f}',flush=True)



def choose(rows,chem,fpnet):
    usable=[]
    for r in rows:
        ad=r.adduct
        if ad not in chem.ADDUCTS or not np.isfinite(r.precursor_mz) or r.precursor_mz<=0:continue
        mz,it=fpnet.prep_peaks(r.ms2_mzs,r.ms2_normalized_intensities,r.precursor_mz)
        if len(mz)<3:continue
        ce=np.asarray(r.collision_energy_ev,float).reshape(-1);ce=ce[np.isfinite(ce)]
        neutral=float(chem.neutral_mass(np.array([r.precursor_mz]),np.array([ad]))[0])
        if not np.isfinite(neutral) or neutral<=0:continue
        item=dict(mz=mz,it=it,prec=r.precursor_mz,adduct_ix=chem.adduct_index(ad),
                  ce=float(ce.mean()) if len(ce) else 0.,ce_known=float(bool(len(ce))),
                  n_merged=1,mode=1. if ad.endswith('+') else -1.)
        usable.append((len(mz),ad,neutral,item))
    usable.sort(key=lambda x:-x[0])
    selected=[];seen=set()
    for _,ad,m,item in usable:
        sig=(ad,round(item['ce'],1),item['ce_known'])
        if sig in seen:continue
        selected.append((ad,m,item));seen.add(sig)
        if len(selected)==8:break
    return selected
def rank_query(spectra, logits, masses, keys, packed, nbits):
    ids = []
    windows = []
    for s in spectra:
        mass = s['mass']
        lo, hi = np.searchsorted(masses, mass * np.array([1-10e-6,1+10e-6]))
        window = np.arange(lo, hi)
        windows.append(window)
        ids.extend(window)
    union = np.unique(np.asarray(ids, dtype=int))
    if not len(union):
        return [], []
    bits = np.unpackbits(packed[union],axis=1,bitorder='big')[:,:nbits].astype(np.float32)
    scores = bits @ logits.T
    evidence = {}
    for j,(s,window) in enumerate(zip(spectra,windows)):
        positions = np.searchsorted(union,window)
        v = np.full(len(union), -4.)
        if len(positions):
            a = scores[positions,j]
            v[positions] = np.clip((a-a.mean())/max(float(a.std()),1e-6),-3,3)
        evidence.setdefault(s['adduct'],[]).append(v)
    votes=np.stack([np.median(values,axis=0) for values in evidence.values()])
    consensus=np.mean(votes,axis=0)
    def unique(rows):
        return list(dict.fromkeys(keys[rows]))[:25]
    first=np.searchsorted(union,windows[0])
    base=unique(union[first[np.argsort(-scores[first,0],kind='stable')]])
    if len(spectra)==1:
        return base,base
    return base,unique(union[np.lexsort((-scores[:,0],-consensus))])
r21_run()
