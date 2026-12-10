"""Bounded shortlist rerankers; inputs contain no query labels."""
import math
import re
from collections import Counter

MASSES = dict(C=12., H=1.00782503223, N=14.00307400443, O=15.99491461957,
              S=31.9720711744, P=30.97376199842, F=18.99840316273,
              Cl=34.968852682, Br=78.9183376, I=126.9044719, Si=27.976926535)
MODES = ("documentation","formula_consensus","source_agreement","corroborated_challenger")


def formula_mass(formula):
    parts=re.findall(r"([A-Z][a-z]?)(\d*)",formula)
    if not parts or "".join(a+b for a,b in parts)!=formula or any(a not in MASSES for a,b in parts):
        return None
    return sum(MASSES[a]*int(b or 1) for a,b in parts)


def evidence_order(rows, neutral, mode, scale=1.0):
    # row: formula, log substances, log PubMed, LOTUS references, NP flags, source mask
    formulas=Counter()
    for i,row in enumerate(rows[:10]):
        if row[0]:
            formulas[row[0]]+=1/math.sqrt(1+i)
    scores=[]
    independent=[]
    for i,(formula,lsid,lpmid,lotus,npflags,src) in enumerate(rows):
        mass=formula_mass(formula)
        ppm=abs(mass-neutral)/neutral*1e6 if neutral and mass else None
        mass_score=math.exp(-0.5*(ppm/5)**2) if ppm is not None else 0.5
        citation=min(1.,lpmid/3.)
        origin=min(1.,math.log1p(lotus)/2.)
        breadth=min(1.,int(src).bit_count()/4.)
        docs=.46*citation+.31*origin+.13*min(1.,lsid/5.)+.10*breadth
        agreement=min(citation, max(origin, .65*bool(npflags)))
        consensus=formulas[formula]/sum(formulas.values()) if formulas and formula else 0.
        independent.append((citation,origin,agreement))
        if mode=="documentation":
            signal=1.65*docs+.35*agreement
        elif mode=="formula_consensus":
            signal=.75*mass_score+.50*consensus+1.10*docs
        elif mode=="source_agreement":
            signal=1.10*docs+.85*agreement+.35*breadth
        else:
            signal=1.30*docs+1.00*agreement+.25*mass_score
        scores.append(-math.log1p(i)+scale*signal)
    order=sorted(range(len(rows)),key=lambda i:-scores[i])
    if len(order)>1 and order[0]!=0:
        j=order[0]
        keep=(mode=="source_agreement" or j>3)
        if mode=="corroborated_challenger":
            keep=keep or not (j<=2 and rows[0][0] and rows[0][0]==rows[j][0]
                    and independent[j][0]>=.55 and independent[j][1]>=.45
                    and scores[j]-scores[0]>=.15)
        if keep:
            order.remove(0)
            order.insert(0,0)
    return order


from pathlib import Path
import numpy as np
import pandas as pd


def catalogue(pool_file, annotation_file, wanted):
    """Look up structure metadata in the general databases attached to both parents."""
    cols=["lsid","lpmid","lotus_refs","np","src_mask"]
    pool=pd.read_parquet(pool_file,columns=["key"])
    mask=pool.key.isin(wanted).to_numpy()
    ix=np.flatnonzero(mask)
    nums=[np.load(Path(annotation_file).parent/("pool_"+c+".npy"),mmap_mode="r")[ix] for c in cols]
    result=dict(zip(pool.key[mask],zip(*nums)))
    lite=pd.read_parquet(annotation_file,columns=["ik14",*cols])
    for key,*vals in lite[lite.ik14.isin(wanted)].itertuples(index=False,name=None):
        # Multiple records can refer to a single connectivity block.
        old=result.get(key,(0,0,0,0,0))
        result[key]=tuple(max(a,b) for a,b in zip(old[:3],vals[:3]))+(int(old[3])|int(vals[3]),int(old[4])|int(vals[4]))
    return result


import importlib.util
import json
from functools import lru_cache
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors


def apply_overlay(mode, submission, competition, assets):
    pool, = assets.rglob('casmi26-v2-pool/pool_meta.parquet')
    annotation, = [p for p in assets.rglob('pubchemlite_annotations.parquet')
                   if 'casmi26-pubchem-popularity-prior' in str(p)
                   and (p.parent/'pool_lsid.npy').is_file()]
    chem_file, = assets.rglob('casmi26-v4b-models/code/casmi/chem.py')
    spec=importlib.util.spec_from_file_location('casmi_mass_conversion',str(chem_file))
    mass_module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mass_module)
    spectra=pd.read_parquet(competition/'test.parquet',columns=['molecule_id','adduct','precursor_mz'])
    spectra['neutral']=mass_module.neutral_mass(spectra.precursor_mz,spectra.adduct)
    masses=spectra.groupby('molecule_id').neutral.median().dropna().to_dict()
    sub=pd.read_csv(submission,dtype=str,keep_default_na=False)
    assert sub.molecule_id.is_unique and set(sub.molecule_id)<=set(spectra.molecule_id)
    col='smiles' if 'smiles' in sub else 'predicted_smiles'

    @lru_cache(maxsize=None)
    def identify(smiles):
        mol=Chem.MolFromSmiles(smiles) if smiles else None
        if mol is None:
            return '', ''
        key=mass_module.score_key(smiles) or Chem.MolToInchiKey(mol)[:14]
        return key,rdMolDescriptors.CalcMolFormula(mol)

    lists=[s.split(';') if ';' in s else s.split() for s in sub[col]]
    keys={identify(s)[0] for lst in lists for s in lst[:25]}-{''}
    priors=catalogue(pool,annotation,keys)
    changed=leaders=0
    for i,(mid,lst) in enumerate(zip(sub.molecule_id,lists)):
        if len(lst)<2:
            continue
        rows=[]
        for smiles in lst[:25]:
            key,formula=identify(smiles)
            rows.append((formula,*priors.get(key,(0,0,0,0,0))))
        order=evidence_order(rows,masses.get(mid),mode,1.35)
        assert sorted(order)==list(range(len(rows)))
        if mode=='source_agreement':
            assert order[0]==0
        ranked=[lst[j] for j in order]+lst[25:]
        if ranked!=lst:
            changed+=1
            leaders+=ranked[0]!=lst[0]
            sep=';' if ';' in sub.at[i,col] else ' '
            sub.at[i,col]=sep.join(ranked)
    tmp=submission.with_suffix('.tmp.csv')
    sub.to_csv(tmp,index=False)
    check=pd.read_csv(tmp,dtype=str,keep_default_na=False)
    assert check.equals(sub)
    tmp.replace(submission)
    diag=dict(method=mode,rows=len(sub),changed_lists=changed,changed_leaders=leaders,
              matched_structures=len(priors),unique_structures=len(keys),neutral_mass_rows=sum(k in masses for k in sub.molecule_id))
    (submission.parent/'evidence-diagnostics.json').write_text(json.dumps(diag,indent=2))
    return diag

import time as _ov_time, traceback as _ov_tb
try:  # ours: session guard + fail closed in the rerun (apply_overlay writes through tmp + replace)
    if _ov_time.time() - NB_T0 > 8.6 * 3600:
        print('[overlay] skipped: session guard, submission.csv kept', flush=True)
    else:
        print(apply_overlay('formula_consensus', Path('/kaggle/working/submission.csv'), Path(COMP), Path('/kaggle/input')))
except Exception:
    _ov_tb.print_exc()
    if not IS_RERUN:
        raise
    print('[overlay] failed in the scoring rerun, submission.csv kept', flush=True)
