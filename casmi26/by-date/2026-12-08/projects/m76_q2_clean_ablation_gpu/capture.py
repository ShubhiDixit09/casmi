from pathlib import Path
import json, math, os, signal, subprocess, sys, time
from collections import defaultdict
from functools import lru_cache
import numpy as np
import pandas as pd

WORK=Path('/kaggle/working')
START=time.monotonic()
LIMIT=START+10800
def hard_stop(*_):
    raise SystemExit('M76 Q2 3-hour session guard')
signal.signal(signal.SIGALRM,hard_stop)
signal.alarm(10800)
CACHE=_pf_mount('krishnaanchal','casmi26-m76-live-k0-150-v3','notebooks')/'backtest_k0_frozen'
if not (CACHE/'ground_truth.parquet').is_file():
    raise FileNotFoundError(CACHE)
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
if rdBase.rdkitVersion!='2026.03.3':
    raise RuntimeError(rdBase.rdkitVersion)
RDLogger.DisableLog('rdApp.*')
taut=rdMolStandardize.TautomerEnumerator()
@lru_cache(None)
def identity(s):
    m=Chem.MolFromSmiles(s)
    return Chem.MolToInchiKey(taut.Canonicalize(m))[:14] or None if m is not None else None
@lru_cache(None)
def formula(s):
    m=Chem.MolFromSmiles(s)
    return rdMolDescriptors.CalcMolFormula(m) if m is not None else None

def read_ranks(label):
    path=CACHE/(label+'_submission.csv')
    return pd.read_csv(path,dtype=str,keep_default_na=False).set_index('molecule_id',verify_integrity=True).smiles.map(lambda s:s.split(';')[:25]).to_dict()

BASE=read_ranks('m1')
truth_frame=pd.read_parquet(CACHE/'ground_truth.parquet').set_index('query_id',verify_integrity=True)
TRUTH={str(q):identity(s) for q,s in truth_frame.true_smiles.items()}
REGIME=truth_frame.regime.to_dict()
DIRECT=json.loads((CACHE/'direct_lib_sim.json').read_text())
spectra=pd.read_parquet(CACHE/'test.parquet')
if len(BASE)!=150 or len(spectra)!=419 or set(spectra.molecule_id.astype(str))!=set(BASE) or set(TRUTH)!=set(BASE):
    raise ValueError(f'M76 cohort mismatch: {len(BASE)} molecules, {len(spectra)} spectra')
if round(np.mean([reciprocal(row,TRUTH[q],identity) for q,row in BASE.items()]),6)!=.679392:
    raise ValueError('Frozen M1 baseline mismatch')
spectra=spectra.assign(molecule_id=spectra.molecule_id.astype(str),q2_sid=np.arange(len(spectra)))
evidence=pd.read_parquet(CACHE/'pre_vt_state/frozen_candidate_evidence.parquet',columns=['molecule_id','library_max'])
LIBMAX=evidence.groupby('molecule_id').library_max.max().to_dict()
pairs=defaultdict(list)
for row in spectra.itertuples(index=False):
    if np.isfinite(row.precursor_mz):
        pairs[(str(row.adduct),str(row.ionization_mode))].append(row)
groups={}
source_groups={q:list(frame.itertuples(index=False)) for q,frame in spectra.groupby('molecule_id',sort=True)}
for q,rows in source_groups.items():
    groups[(q,False)]=rows
    swapped=[]
    for row in rows:
        options=[p for p in pairs[(str(row.adduct),str(row.ionization_mode))]
                 if p.molecule_id!=q and abs(p.precursor_mz-row.precursor_mz)<=2.]
        if not options:
            break
        peer=min(options,key=lambda p:(abs(p.precursor_mz-row.precursor_mz),int(p.q2_sid)))
        swapped.append(row._replace(ms2_mzs=peer.ms2_mzs,ms2_normalized_intensities=peer.ms2_normalized_intensities))
    if len(swapped)==len(rows):
        groups[(q,True)]=swapped
BLIND_IDS={q for q,blind in groups if blind}
if not BLIND_IDS:
    raise RuntimeError('Matched-mass blind yielded zero paired groups')
print(f'Q2_PANEL|molecules={len(BASE)}|spectra={len(spectra)}|blind_paired={len(BLIND_IDS)}',flush=True)

def finite_list(values):
    if values is None:return []
    return [float(v) for v in np.atleast_1d(values) if np.isfinite(v)]

def strong_peaks(row):
    mz=np.asarray(row.ms2_mzs,dtype=float)
    it=np.asarray(row.ms2_normalized_intensities,dtype=float)
    valid=np.isfinite(mz)&np.isfinite(it)&(mz>0)&(it>0)&(mz<=float(row.precursor_mz)+2)
    x=it[valid]
    return int(np.count_nonzero(x>=.02*x.max())) if len(x) else 0

def physics_spectrum(row):
    mz=np.asarray(row.ms2_mzs,dtype=float);it=np.asarray(row.ms2_normalized_intensities,dtype=float)
    keep=np.isfinite(mz)&np.isfinite(it)&(mz>0)&(it>0)
    ces=finite_list(row.collision_energy_ev)
    return dict(mz=mz[keep].tolist(),it=it[keep].tolist(),prec=float(row.precursor_mz),
                ce=float(np.mean(ces)) if ces else None,adduct=str(row.adduct),
                mode=str(row.ionization_mode).lower(),instrument=str(row.instrument_type))

RAW=[]
RAW_PATH=WORK/'m76_q2_raw_scores.parquet'
def write_cache():
    temporary=RAW_PATH.with_suffix('.tmp')
    pd.DataFrame(RAW).to_parquet(temporary,index=False)
    temporary.replace(RAW_PATH)

def add_raw(q,blind,view,channel,candidate,native=None,cosine=None,entropy=None,row=None):
    RAW.append(dict(query_id=q,blind=blind,view=view,channel=channel,smiles=candidate,
                    spectrum_id=int(row.q2_sid) if row is not None else None,
                    adduct=str(row.adduct) if row is not None else None,
                    polarity=str(row.ionization_mode) if row is not None else None,
                    n_peaks_strong=strong_peaks(row) if row is not None else None,
                    native=native,cosine=cosine,entropy=entropy))

score_rows=[]
neural_groups={}
for (q,blind),rows in groups.items():
    for view,subset in [('all',rows),('positive',[r for r in rows if str(r.ionization_mode).lower()=='positive'])]:
        if not subset:
            continue
        run_id=f'{q}/{int(blind)}/{view}'
        neural_groups[run_id]=(q,blind,view,subset)
        score_rows.extend(r._replace(molecule_id=run_id) for r in subset)
neural_input=pd.DataFrame.from_records(score_rows,columns=spectra.columns)
neural_rankings={key:BASE[group[0]] for key,group in neural_groups.items()}
neural=capture_neural(neural_input,neural_rankings)
for channel,out in neural.items():
    finite=0
    polarity={'positive':set(),'negative':set()}
    for i,(key,(q,blind,view,rows)) in enumerate(neural_groups.items(),1):
        values=out.get(key,{})
        has_signal=False
        for candidate in BASE[q]:
            score=values.get(candidate)
            score=float(score) if score is not None and np.isfinite(score) else None
            add_raw(q,blind,view,channel,candidate,native=score)
            if view=='all':
                finite+=score is not None
                has_signal|=score is not None
        if has_signal and not blind:
            for r in rows:
                mode=str(r.ionization_mode).lower()
                if mode in polarity:polarity[mode].add(q)
        if i%25==0:
            print(f'Q2_PROGRESS|channel={channel}|groups={i}/{len(neural_groups)}',flush=True)
    eligible=sum(len(BASE[g[0]]) for g in neural_groups.values() if g[2]=='all')
    if not finite:
        raise ValueError(f'No finite predictions for {channel}')
    print(f'Q2_NEURAL_COVERAGE|channel={channel}|pos_n={len(polarity["positive"])}|neg_n={len(polarity["negative"])}|finite_rate={finite/eligible:.6f}',flush=True)
    write_cache()
