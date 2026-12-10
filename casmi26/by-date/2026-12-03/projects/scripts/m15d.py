import functools
import json
import multiprocessing as mp
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

ROOT = Path('/kaggle/input')
START = time.monotonic()
MODES = ('structure_removed_from_pool','structure_in_pool_no_reference','reference_in_other_libraries')


def emit(*p):
    print('M15D|'+'|'.join(map(str,p)),flush=True)


def load_queries():
    global QUERIES,ZZ,KEYMAP,VALID
    st = pd.read_parquet(POOL.with_name('train_structs.parquet'),columns=['sid','inchikey14','key','smiles'])
    sid = dict(zip(st.inchikey14,st.sid))
    KEYMAP = dict(zip(st.inchikey14,st.key))
    f = pd.read_parquet(FOLD.with_name('split.parquet')).set_index('sid')['fold']
    cols = ['inchikey14','normalized_smiles','ingest_lib','adduct','precursor_mz','ms2_mzs',
            'ms2_normalized_intensities','collision_energy_ev']
    frame = pd.read_parquet(TRAIN,columns=cols,filters=[('ingest_lib','=','enveda-np-examples')])
    keys = set(frame.inchikey14.dropna())
    frame = pd.read_parquet(TRAIN,columns=cols,filters=[('inchikey14','in',sorted(keys)),('adduct','in',['[M+H]+','[M-H]-'])])
    assert len(keys)==250 and all(f.get(sid.get(k,-1),'train') in ('hold','np') for k in keys)
    qry = {}
    for r in frame.itertuples(index=False):
        k,a,p = r.inchikey14,r.adduct,float(r.precursor_mz)
        if not np.isfinite(p) or p<=0:
            continue
        rank = (r.ingest_lib=='enveda-np-examples',len(r.ms2_mzs))
        if k in qry and rank<=qry[k][0]:
            continue
        pm,pi = fpnet.prep_peaks(r.ms2_mzs,r.ms2_normalized_intensities,p)
        if len(pm)<3:
            continue
        mz,it = peaks(r)
        ix = np.argsort(mz[:30])
        sig = mz[ix],np.sqrt(it[ix])/max(np.sqrt(it[ix].sum()),1e-30),p
        ce = np.asarray(r.collision_energy_ev if r.collision_energy_ev is not None else [],float).reshape(-1)
        ce = ce[np.isfinite(ce)]
        polarity = 1 if a=='[M+H]+' else -1
        item = dict(mz=pm,it=pi,prec=p,adduct_ix=chem.adduct_index(a),ce=float(ce.mean()) if len(ce) else 0.,
                    ce_known=float(bool(len(ce))),n_merged=1,mode=float(polarity))
        qry[k] = rank,(k,p-polarity*1.007276,a,str(r.normalized_smiles),sig),item
    idx = sorted(keys)
    QUERIES = [qry[k][1] if k in qry else (k,np.nan,'',None,None) for k in idx]
    VALID = [i for i,k in enumerate(idx) if k in qry]
    model = fpnet.ModelBank([str(FOLD)],device='cpu')
    items = [qry[idx[i]][2] for i in VALID]
    z = np.concatenate([model.logits_el(items[i:i+32])[0] for i in range(0,len(items),32)])
    ZZ = np.zeros((len(idx),len(BITS)),np.float32)
    ZZ[VALID] = z


def panel_lists():
    global LISTS,STRUCT
    main = next(p for p in ROOT.rglob('main_candidates.parquet') if 'panel-benchmark' in str(p))
    table = pd.read_parquet(main,columns=['scenario','molecule','rank','candidate_key'])
    table = table[table.scenario.isin(MODES)&table['rank'].between(1,25)].dropna(subset=['candidate_key'])
    table = table.sort_values('rank',kind='stable')
    LISTS = {}
    for mode in MODES:
        groups = table[table.scenario.eq(mode)].groupby('molecule').candidate_key.apply(list).to_dict()
        LISTS[mode] = [list(dict.fromkeys(groups.get(KEYMAP[k],groups.get(k,[])))) for k,*_ in QUERIES]
    wanted = {k for lists in LISTS.values() for ls in lists for k in ls}
    lookup = dict(zip(PK,np.arange(len(PK))))
    STRUCT = {k:(PS[lookup[k]],PM[lookup[k]]) for k in wanted if k in lookup}
    missing = wanted-set(STRUCT)
    if missing:
        pc = pd.read_parquet(main.with_name('pubchem_candidates.parquet'),columns=['tier_row','scorer_key','connectivity'])
        pc = pc[pc.scorer_key.isin(missing)|pc.connectivity.isin(missing)].drop_duplicates('tier_row')
        m = next(ROOT.rglob('pubchem_tier__pc_mass.npy'))
        mass = np.load(m,mmap_mode='r')
        offsets = np.load(m.with_name('pubchem_tier__pc_off.npy'),mmap_mode='r')
        data = np.load(m.with_name('pubchem_tier__pc_smiles.npy'),mmap_mode='r')
        for r in pc.sort_values('tier_row').itertuples(index=False):
            j = int(r.tier_row)
            if not 0<=j<len(mass):
                continue
            keys = {r.scorer_key,r.connectivity}&missing
            if keys:
                smi = bytes(data[int(offsets[j]):int(offsets[j+1])]).decode('ascii')
                for k in keys:
                    if chem.score_key(smi)==k:
                        STRUCT[k] = smi,float(mass[j])
                        missing.discard(k)
    return len(wanted),len(missing)


@functools.lru_cache(maxsize=5000)
def fingerprint(s):
    fp = chem.raw_fingerprint(s)
    return fp[BITS].astype(np.float32) if fp is not None else None


def graph():
    links=[[] for _ in QUERIES]
    for j,i in enumerate(VALID):
        a,s = QUERIES[i][2],QUERIES[i][4]
        for t in VALID[j+1:]:
            if a!=QUERIES[t][2]:
                continue
            sc,n = mcos(*s,*QUERIES[t][4])
            if sc>=.60 and n>=6:
                links[i].append((sc,t))
                links[t].append((sc,i))
    return links


def truth_rank(i,items):
    k = QUERIES[i][0]
    good = {k,KEYMAP[k]}
    return next((r for r,t in enumerate(items[:25],1) if t in good),26)


def metric(rows):
    return np.mean([1/r if r<=25 else 0 for r in rows])


def recovery(task):
    i,seeds = task
    raw,m,*_ = QUERIES[i]
    known = {raw,KEYMAP[raw]}
    hits,generated = set(),{}
    for steps in (1,2):
        for seed,mass in seeds:
            for s in derive(seed,delta=m-mass,tol=.004,max_steps=steps,max_per_analog=300):
                mol = Chem.MolFromSmiles(s)
                if mol is None or abs(ExactMolWt(mol)-m)>.004:
                    continue
                key = chem.score_key(s)
                if key in known or Chem.MolToInchiKey(mol)[:14]==raw:
                    hits.add(steps)
                    key = KEYMAP[raw]
                if key and steps==2:
                    generated.setdefault(key,s)
    z = ZZ[i]
    scores = {}
    for k,s in generated.items():
        x = fingerprint(s)
        if x is not None:
            scores[k] = float(x@z)
    out = []
    fired = 0
    for mode in MODES[:2]:
        incoming = LISTS[mode][i]
        gen = sorted(set(scores)-set(incoming),key=lambda k:(-scores[k],k))
        if mode==MODES[0]:
            fired = len(gen)
        tail = (incoming[:2]+gen[:8]+incoming[2:])[:25]
        free = tail
        incoming_scores = []
        if gen:
            for key in incoming:
                fp = fingerprint(STRUCT[key][0]) if key in STRUCT else None
                incoming_scores.append(float(fp@z) if fp is not None else np.nan)
        if gen and incoming_scores and np.isfinite(incoming_scores[0]) and scores[gen[0]]>incoming_scores[0]+1.5:
            free = ([gen[0]]+incoming[:2]+gen[1:8]+incoming[2:])[:25]
        out.append((truth_rank(i,tail),truth_rank(i,free)))
    return i,1 in hits,2 in hits,fired,out


def postnet(links):
    split = np.random.default_rng(20261127).permutation(len(QUERIES))
    anchors = set(split[:125])
    baseline, lock, free = [],[[],[]],[[],[]]
    linked = 0
    for i in split[125:]:
        incoming = LISTS[MODES[1]][i]
        base_rank = truth_rank(i,incoming)
        baseline.append(base_rank)
        feeds = []
        for v,j in links[i]:
            anchor = LISTS[MODES[2]][j]
            if j in anchors and anchor and anchor[0] in STRUCT:
                smi,m = STRUCT[anchor[0]]
                a = fingerprint(smi)
                if a is not None:
                    feeds.append((v**4,m,a))
        if feeds:
            linked += 1
        v = np.zeros(len(incoming))
        ok = []
        for j,k in enumerate(incoming):
            if k not in STRUCT:
                continue
            smi,m = STRUCT[k]
            c = fingerprint(smi)
            if c is None:
                continue
            ok.append(j)
            if not feeds:
                continue
            wsum = 0.
            for w,am,a in feeds:
                plausible = bool(matching_transforms(m-am,tol=.004,max_steps=2))
                weight = w*(1. if plausible else .5)
                overlap = float(a@c)
                v[j] += weight*overlap/max(float(a.sum()+c.sum())-overlap,1.)
                wsum += w
            v[j] /= max(wsum,1e-12)
        for t,lam in enumerate((.35,.70)):
            for locked,dest in ((True,lock[t]),(False,free[t])):
                order = np.arange(len(incoming))
                idx = np.array([j for j in ok if not locked or j!=0],int)
                if feeds and len(idx)>1:
                    z = zn(v[idx])
                    comb = -1.5*np.log(idx+1)+lam*z
                    order[idx] = idx[np.argsort(-comb,kind='stable')]
                dest.append(truth_rank(i,[incoming[j] for j in order]))
    def flips(seq):
        return f'{sum(a!=1 and b==1 for a,b in zip(baseline,seq))},{sum(a==1 and b!=1 for a,b in zip(baseline,seq))}'
    emit('POSTNET',f'n_eval={len(baseline)}',f'n_linked={linked}',f'base_mrr={metric(baseline):.6f}',
         f'lock1_035={metric(lock[0]):.6f}',f'lock1_070={metric(lock[1]):.6f}',
         f'free1_035={metric(free[0]):.6f}',f'free1_070={metric(free[1]):.6f}',
         f'free1_035_resc_dmg={flips(free[0])}',f'free1_070_resc_dmg={flips(free[1])}',
         'base_score=-1.5log(rank)','plausibility=transform_mass_match')


def derivation(links):
    from threadpoolctl import threadpool_limits
    base = [[truth_rank(i,ls) for i,ls in enumerate(LISTS[m])] for m in MODES[:2]]
    assert abs(metric(base[0])-.3605333333)<1e-6,metric(base[0])
    missing = {i for i,r in enumerate(base[0]) if r==26}
    target = [i for i in VALID if base[0][i]>1]
    with threadpool_limits(limits=4,user_api='blas'):
        analog = mass_analogs(target,START+237)
    if analog is None:
        emit('ANALOG','ERROR','exact_analog_mass_scan_timed_out')
        analog = np.full((len(target),5),-1)
    tasks=[]
    for i,rows in zip(target,analog):
        seeds=[]
        for _,j in sorted(links[i],reverse=True)[:3]:
            pred = LISTS[MODES[1]][j]
            if pred and pred[0] in STRUCT and pred[0] not in {QUERIES[i][0],KEYMAP[QUERIES[i][0]]}:
                seeds.append(STRUCT[pred[0]])
        seeds.extend((PS[j],PM[j]) for j in rows if j>=0)
        tasks.append((i,list(dict.fromkeys(seeds))))
    with threadpool_limits(limits=1,user_api='blas'),mp.get_context('fork').Pool(4) as workers:
        done = collect(workers,tasks,START+281,recovery)
    miss = [r for r in done if r[0] in missing]
    fired = [r[3] for r in done if r[3]]
    emit('STEP_SPLIT',f'missing={len(missing)}',f'rec_1step={sum(r[1] for r in miss)}',
         f'rec_strict2step={sum(r[2] and not r[1] for r in miss)}',
         f'rec_total={sum(r[1] or r[2] for r in miss)}',
         f'mean_cands_when_fired={np.mean(fired) if fired else 0:.3f}',
         f'pct_fired={100*len(fired)/len(QUERIES):.3f}',f'evaluated={len(done)}/{len(target)}',
         f'missing_evaluated={len(miss)}')
    for t,label in enumerate(('CLASS3_MRR','INPOOL_DMG')):
        tail,free = [*base[t]],[*base[t]]
        for i,_,_,_,r in done:
            tail[i],free[i] = r[t]
        def delta(seq):
            return sum(b<a for a,b in zip(base[t],seq)),sum(b>a for a,b in zip(base[t],seq))
        tr,td = delta(tail)
        fr,fd = delta(free)
        emit(label,f'base={metric(base[t]):.6f}',f'tail_r3={metric(tail):.6f}',f'score_r1={metric(free):.6f}',
             f'rescues={tr},{fr}',f'damages={td},{fd}')


def main():
    global POOL,FOLD,TRAIN,PM,PK,PS,PFP,BITS,chem,fpnet,Chem,derive,matching_transforms,ExactMolWt
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    wheel = next(p for p in ROOT.rglob('rdkit-2026.3.3-*.whl') if tag in p.name)
    subprocess.run([sys.executable,'-m','pip','install','-q','--no-index','--no-deps',str(wheel)],check=True,capture_output=True)
    code = next(p for p in ROOT.rglob('fpnet.py') if 'casmi26-v3-models' in p.parts)
    sys.path.insert(0,str(code.parent.parent))
    from casmi import chem,fpnet
    from casmi.derive import derive,matching_transforms
    from rdkit import Chem,RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt as ExactMolWt
    import torch
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(4)
    POOL = next(p for p in ROOT.rglob('pool_meta.parquet') if 'casmi26-v2-pool' in p.parts)
    FOLD = next(ROOT.rglob('fpnet_fold0.pt'))
    TRAIN = next(p for p in ROOT.rglob('train.parquet') if 'mass-spectra' in str(p).lower())
    p = pd.read_parquet(POOL,columns=['key','smiles','mass'])
    PM,PK,PS = p.mass.to_numpy(),p.key.to_numpy(),p.smiles.to_numpy()
    PFP = np.load(POOL.with_name('pool_fp.npy'),mmap_mode='r')
    BITS = np.load(POOL.with_name('fp_bits.npy'))
    assert np.array_equal(BITS,np.load(FOLD.with_name('fp_bits.npy')))
    load_queries()
    torch.set_num_threads(1)
    total,missing = panel_lists()
    emit('COVERAGE',f'query_spectra={len(VALID)}/{len(QUERIES)}',f'incoming_keys={total}',f'unknown_structures={missing}')
    links=graph()
    postnet(links)
    derivation(links)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        f=traceback.extract_tb(exc.__traceback__)[-1]
        emit('ERROR',type(exc).__name__,str(exc).replace('\n',' ')[:180],f'{f.name}:{f.lineno}')
    finally:
        emit('RUNTIME',f'{time.monotonic()-START:.2f}s')
