import json
import multiprocessing as mp
import os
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
ATOMS = ('C','H','N','O','P','S','F','Cl','Br','I')
MASS = np.array([12.,1.00782503223,14.00307400443,15.99491461957,30.97376199842,
                 31.9720711744,18.99840316273,34.968852682,78.9183376,126.904473])
DB = np.array([2,-1,1,0,1,0,-1,-1,-1,-1],np.int64)


def emit(*p):
    print('M15C|'+'|'.join(map(str,p)),flush=True)


@njit
def explain(f, goal, tol):
    db_total = sum(f*DB)
    cur = np.zeros(8,np.int64)
    residue, rest = 0.,0
    while True:
        rem = goal-residue
        if -tol <= rem <= 12*f[0]+MASS[1]*f[1]+tol:
            first = max(0,int(np.ceil((rem-tol-MASS[1]*f[1])/12)))
            last = min(f[0],int(np.floor((rem+tol)/12)))
            for c in range(first,last+1):
                h0 = max(0,int(np.ceil((rem-12*c-tol)/MASS[1])),2*c+rest-db_total-3)
                h1 = min(f[1],int(np.floor((rem-12*c+tol)/MASS[1])),2*c+rest+3)
                if h0<=h1:
                    return True
        j = 0
        while j<8:
            old = cur[j]
            if old<f[j+2] and residue+MASS[j+2]<=goal+tol:
                cur[j] = old+1
                residue += MASS[j+2]
                rest += DB[j+2]
                break
            residue -= old*MASS[j+2]
            rest -= old*DB[j+2]
            cur[j] = 0
            j += 1
        if j==8:
            return False


@njit
def subscore(f, mz, it, polarity):
    parent = f.copy()
    parent[1] += polarity
    if parent[1]<0 or not len(mz):
        return 0.,1.
    good,total,unexp,top = 0.,0.,0.,0.
    for j in range(len(mz)):
        w = np.sqrt(it[j])
        total += w
        ok = explain(parent,mz[j]+polarity*.000548579909,max(.005,15e-6*mz[j]))
        if ok:
            good += w
        if j<5:
            top += it[j]
            if not ok:
                unexp += it[j]
    return good/max(total,1e-30),unexp/max(top,1e-30)


@njit
def mcos(a,x,pa,b,y,pb):
    opts = np.empty(len(a)*len(b),np.float64)
    left,right = np.empty(len(opts),np.int64),np.empty(len(opts),np.int64)
    n = 0
    for i in range(len(a)):
        for j in range(len(b)):
            d = a[i]-b[j]
            if abs(d)<=.0101 or abs(d-(pa-pb))<=.0101:
                opts[n],left[n],right[n] = x[i]*y[j],i,j
                n += 1
    ua,ub = np.zeros(len(a),np.bool_),np.zeros(len(b),np.bool_)
    score,count = 0.,0
    for k in np.argsort(opts[:n])[::-1]:
        i,j = left[k],right[k]
        if not ua[i] and not ub[j]:
            ua[i],ub[j] = True,True
            score += opts[k]
            count += 1
    return score,count


def zn(x):
    return (x-x.mean())/max(x.std(),1e-8)


def unpack(ids):
    return np.unpackbits(PFP[ids],axis=1)[:,:len(BITS)].astype(np.float32)


def peaks(r):
    mz,it = np.asarray(r.ms2_mzs,float),np.asarray(r.ms2_normalized_intensities,float)
    ok = np.isfinite(mz)&np.isfinite(it)&(mz>0)&(it>0)
    mz,it = mz[ok],it[ok]
    ix = np.argsort(-it,kind='stable')
    return mz[ix],it[ix]


def vsm(i):
    return bytes(VTX[int(VTO[i]):int(VTO[i+1])]).decode('ascii')


def formula(s):
    m = Chem.MolFromSmiles(s)
    return MolFormula(m) if m is not None else ''


def vt_bounds(m):
    return np.searchsorted(VTM,[m*(1-3e-6),m*(1+4.6e-6)])


def evaluate(i, vt=False):
    start = time.perf_counter()
    q,blind = QUERIES[i],QUERIES[BLIND[i]]
    z, el = ZZ[i],EE[i]
    key,m,a,sm,sz,si,_ = q
    k = KEYMAP[key]
    if vt:
        lo,hi = vt_bounds(m)
        rows = []
        true = chem.raw_fingerprint(sm)
        if true is None:
            return
        for j in range(lo,hi):
            s = vsm(j)
            if s==sm:
                continue
            f = chem.raw_fingerprint(s)
            if f is not None:
                rows.append((j,s,float(f[BITS].astype(np.float32)@z)))
        if len(rows)<29:
            return
        fz = zn(np.asarray([r[2] for r in rows]+[float(true[BITS].astype(np.float32)@z)]))
        pr = np.asarray(LP[[r[0] for r in rows]],np.float64)
        pr[~np.isfinite(pr)] = 0.
        scores = fz[:-1]+.25*pr
        chosen,seen = [],{k,key}
        for j in np.argsort(-scores,kind='stable'):
            s = rows[j][1]
            sk = chem.score_key(s)
            if sk and sk not in seen:
                seen.add(sk)
                chosen.append(j)
                if len(chosen)==29:
                    break
        if len(chosen)<29:
            return
        fs = [formula(sm)]+[formula(rows[j][1]) for j in chosen]
        base = np.r_[fz[-1],scores[chosen]]
        truth = np.arange(30)==0
    else:
        lo,hi = np.searchsorted(PM,[m*(1-10e-6),m*(1+10e-6)])
        ids = np.arange(lo,hi)
        score = unpack(ids)@z
        take = np.argsort(-score,kind='stable')[:30]
        ids = ids[take]
        base = score[take]
        fs = PF[ids]
        truth = PK[ids]==k
    if not len(base):
        return a,[0]*13,False,time.perf_counter()-start,0.
    pp = 1 if a=='[M+H]+' else -1
    pred, s1, s2, un = {},{},{},{}
    for f in set(fs):
        d = chem.parse_formula(f) or {}
        v = np.array([d.get(e,0) for e in ATOMS],np.int64)
        pred[f] = -np.abs(el-np.log1p(v)).sum()
        s1[f],un[f] = subscore(v,sz,si,pp)
        s2[f],_ = subscore(v,blind[4],blind[5],pp)
    e = zn(np.array([pred[f] for f in fs]))
    sub = zn(np.array([s1[f] for f in fs]))
    bl = zn(np.array([s2[f] for f in fs]))
    eb = zn(np.array([-np.abs(EE[BLIND[i]]-np.log1p([((chem.parse_formula(f) or {}).get(x,0)) for x in ATOMS])).sum() for f in fs]))
    opts = [base]
    for v in (.15,.30,.50):
        opts.extend((base+v*e,base+v*sub,base+v*(e+sub),base+v*(eb+bl)))
    r = []
    for values in opts:
        hit = np.flatnonzero(truth[np.argsort(-values,kind='stable')])
        r.append(int(hit[0])+1 if len(hit) else 0)
    return a,r,len(set(fs))>1,time.perf_counter()-start,float(np.mean(list(un.values())))


def run_eval(index):
    i,vt = index
    return vt,evaluate(i,vt)


def report(rows,label):
    for a in ('[M+H]+','[M-H]-'):
        seq = [r for r in rows if r[0]==a]
        if not seq:
            emit('FEAS',label,a,'n=0')
            continue
        r = np.asarray([x[1] for x in seq])
        rr = np.divide(1.,r,out=np.zeros_like(r,dtype=float),where=(r>0)&(r<=25))
        top = (r==1).mean(0)
        metrics = [f'{m:.6f},{t:.6f}' for m,t in zip(rr.mean(0),top)]
        fields = ['base='+metrics[0]]
        for j,w in enumerate((.15,.30,.50)):
            fields += [f'w{w}_{k}={metrics[1+j*4+t]}' for t,k in enumerate(('el','sub','both','blind'))]
        emit('FEAS',label,a,f'n={len(seq)}',f'n_multi_formula_queries={sum(x[2] for x in seq)}',
             f'ms_per_molecule={1000*np.mean([x[3] for x in seq]):.3f}',
             f'unexp_top5={np.mean([x[4] for x in seq]):.6f}',*fields)


def selection():
    global QUERIES,BLIND,ZZ,EE,KEYMAP
    val = json.loads(next(ROOT.rglob('val_split_v2.json')).read_text())
    st = pd.read_parquet(POOL.with_name('train_structs.parquet'),columns=['sid','inchikey14','key','smiles'])
    KEYMAP = dict(zip(st.inchikey14,st.key))
    sid = dict(zip(st.inchikey14,st.sid))
    fs = pd.read_parquet(FOLD.with_name('split.parquet')).set_index('sid')['fold']
    np_keys = set(val['np_examples'])
    keys = np_keys|{k for k in val['coconut'] if fs.get(sid.get(k,-1),'train') in ('np','hold')}
    assert all(fs.get(sid.get(k,-1),'train') in ('np','hold') for k in keys)
    cols = ['inchikey14','normalized_smiles','ingest_lib','adduct','precursor_mz','ms2_mzs',
            'ms2_normalized_intensities','collision_energy_ev']
    rows = pd.read_parquet(TRAIN,columns=cols,filters=[('inchikey14','in',sorted(keys)),('adduct','in',['[M+H]+','[M-H]-'])])
    queries, weaker = {},{}
    for r in rows.itertuples(index=False):
        k,a,prec = r.inchikey14,r.adduct,float(r.precursor_mz)
        if not np.isfinite(prec) or prec<=0:
            continue
        priority = (r.ingest_lib=='enveda-np-examples',len(r.ms2_mzs))
        if k in queries and priority<=queries[k][0]:
            continue
        mz,it = peaks(r)
        pm,pi = fpnet.prep_peaks(r.ms2_mzs,r.ms2_normalized_intensities,prec)
        polarity = 1 if a=='[M+H]+' else -1
        m = prec-polarity*1.007276
        ce = np.asarray(r.collision_energy_ev if r.collision_energy_ev is not None else [],float).reshape(-1)
        ce = ce[np.isfinite(ce)]
        sub = np.flatnonzero(mz<prec-1.5)[:30]
        net = np.argsort(mz[:30])
        sig = (mz[net],np.sqrt(it[net])/max(np.sqrt(it[net].sum()),1e-30),prec)
        item = dict(mz=pm,it=pi,prec=prec,adduct_ix=chem.adduct_index(a),ce=float(ce.mean()) if len(ce) else 0.,
                    ce_known=float(bool(len(ce))),n_merged=1,mode=float(polarity))
        item_data = (priority,(k,m,a,str(r.normalized_smiles),mz[sub],it[sub],sig),item)
        if len(r.ms2_mzs)>=3 and len(pm)>=3:
            queries[k] = item_data
        elif k not in weaker or priority>weaker[k][0]:
            weaker[k] = item_data
    valid = sorted(set(queries)&set(KEYMAP))
    assert len(valid)==338 and len(set(valid)&np_keys)==248,len(valid)
    extra = sorted((np_keys-set(valid))&set(weaker)&set(KEYMAP))
    ids = valid+extra
    query_data = {**weaker,**queries}
    QUERIES = [query_data[k][1] for k in ids]
    items = [query_data[k][2] for k in ids]
    bank = fpnet.ModelBank([str(FOLD)],device='cpu')
    results = [bank.logits_el(items[i:i+32]) for i in range(0,len(items),32)]
    ZZ,EE = [np.concatenate(t) for t in zip(*results)]
    BLIND = np.arange(len(QUERIES))
    for a in ('[M+H]+','[M-H]-'):
        iv = np.array([i for i in range(len(valid)) if QUERIES[i][2]==a])
        BLIND[iv] = np.roll(iv,1)
    return np_keys,len(valid),st


def collect(workers,tasks,limit,handler):
    job = workers.imap_unordered(handler,tasks,chunksize=1)
    out = []
    for _ in tasks:
        try:
            value = job.next(timeout=max(.01,limit-time.monotonic()))
            out.append(value)
        except mp.TimeoutError:
            break
        if time.monotonic()>=limit:
            break
    return out


def mass_analogs(ids,deadline):
    # Batch every full ±200 Da window with the same exact packed FPNet dot product.
    n = len(ids)
    limits = np.array([QUERIES[i][1] for i in ids])
    Z = np.ascontiguousarray(ZZ[ids].T,dtype=np.float32)
    lo = np.searchsorted(PM,limits-200.)
    hi = np.searchsorted(PM,limits+200.,'right')
    best = np.full((5,n),-np.inf,np.float32)
    chosen = np.full((5,n),-1,np.int64)
    for a in range(int(lo.min()),int(hi.max()),3072):
        if time.monotonic()>=deadline:
            return None
        b = min(a+3072,int(hi.max()))
        rows = np.arange(a,b)
        cols = np.flatnonzero((lo<b)&(hi>a))
        if not len(cols):
            continue
        vals = unpack(rows)@Z[:,cols]
        wanted = np.array([KEYMAP[QUERIES[ids[c]][0]] for c in cols])
        ok = (rows[:,None]>=lo[cols])&(rows[:,None]<hi[cols])&(PK[rows,None]!=wanted)
        vals[~ok] = -np.inf
        all_v = np.concatenate([best[:,cols],vals])
        all_i = np.concatenate([chosen[:,cols],np.broadcast_to(rows[:,None],vals.shape)])
        take = np.argsort(-all_v,axis=0,kind='stable')[:5]
        best[:,cols] = np.take_along_axis(all_v,take,axis=0)
        chosen[:,cols] = np.take_along_axis(all_i,take,axis=0)
    chosen[~np.isfinite(best)] = -1
    return chosen.T


def solve(task):
    i, net, analog = task
    key,m,*_ = QUERIES[i]
    lo,hi = vt_bounds(m)
    vt = False
    actual = Chem.MolFromSmiles(QUERIES[i][3])
    if actual is not None:
        exact = ExactMolWt(actual)
        isotopic = any(a.GetIsotope() for a in actual.GetAtoms())
        pad = max(2e-5,float(np.spacing(np.asarray(exact,VTM.dtype))))
        rows = range(lo,hi) if isotopic else lo+np.flatnonzero(np.abs(VTM[lo:hi]-exact)<=pad)
        for j in rows:
            mol = Chem.MolFromSmiles(vsm(j))
            if mol is not None and Chem.MolToInchiKey(mol)[:14]==key:
                vt = True
                break
    def run(seeds):
        out = set()
        for row in seeds:
            if row<0:
                continue
            for s in derive(PS[row],delta=m-PM[row],tol=.004,max_steps=2,max_per_analog=300):
                mol = Chem.MolFromSmiles(s)
                if mol is not None and abs(ExactMolWt(mol)-m)<=.004:
                    out.add(Chem.MolToInchiKey(mol)[:14])
        return out
    a,b = run(net),run(analog)
    return i,vt,key in a,key in b,len(a|b)


def bench2(np_keys,st):
    from threadpoolctl import threadpool_limits
    pc = pd.read_parquet(next(p for p in ROOT.rglob('main_candidates.parquet') if 'panel-benchmark' in str(p)),
                         columns=['scenario','molecule','rank','is_truth','candidate_key'])
    missing_frame = pc[pc.scenario.eq('structure_removed_from_pool')]
    truth = {k:int(r) if pd.notna(r) and r>=1 else 26 for k,r in
             missing_frame[missing_frame.is_truth].groupby('molecule')['rank'].min().items()}
    normal = pc[pc.scenario.eq('structure_in_pool_no_reference')&pc['rank'].eq(1)].set_index('molecule').candidate_key.to_dict()
    mounted_ranks = {k:truth.get(k,26) for k in missing_frame.molecule.unique()}
    mounted_base = sum(1/r for r in mounted_ranks.values() if r<=25)/max(1,len(mounted_ranks))
    panel_source = 'mounted'
    panel_base = mounted_base
    if abs(mounted_base-.3605333333)>.005 or sum(r>25 for r in mounted_ranks.values())!=151:
        truth, normal = PANEL_REFERENCE['rank'],PANEL_REFERENCE['top']
        panel_base = sum(1/r for r in truth.values() if r<=25)/len(truth)
        assert abs(panel_base-.3605333333)<1e-8
        panel_source = 'published_0.3605_snapshot'
    lookup = dict(zip(PK,np.arange(len(PK))))
    ix = [i for i,r in enumerate(QUERIES) if r[0] in np_keys]
    target = [i for i in ix if truth.get(KEYMAP[QUERIES[i][0]],truth.get(QUERIES[i][0],26))>1]
    missing = {i for i in target if truth.get(KEYMAP[QUERIES[i][0]],truth.get(QUERIES[i][0],26))>25}
    if len(missing)<145:
        truth,normal = PANEL_REFERENCE['rank'],PANEL_REFERENCE['top']
        panel_source = 'published_0.3605_snapshot'
        panel_base = sum(1/r for r in truth.values() if r<=25)/len(truth)
        target = [i for i in ix if truth.get(KEYMAP[QUERIES[i][0]],truth.get(QUERIES[i][0],26))>1]
        missing = {i for i in target if truth.get(KEYMAP[QUERIES[i][0]],truth.get(QUERIES[i][0],26))>25}
    assert 145<=len(missing)<=151,len(missing)
    net = {i:[] for i in ix}
    unmapped = 0
    for ia,i in enumerate(ix):
        for j in ix[ia+1:]:
            if QUERIES[i][2]!=QUERIES[j][2]:
                continue
            sc,n = mcos(*QUERIES[i][6],*QUERIES[j][6])
            if sc>=.60 and n>=6:
                net[i].append((sc,j))
                net[j].append((sc,i))
    if not target:
        raise RuntimeError('No panel rows eligible for recovery')
    net_seeds = []
    for i in target:
        top = []
        for _,j in sorted(net[i],reverse=True)[:3]:
            key = QUERIES[j][0]
            cand = normal.get(KEYMAP[key],normal.get(key))
            row = lookup.get(cand,-1)
            unmapped += row<0
            if cand!=KEYMAP[QUERIES[i][0]]:
                top.append(row)
        net_seeds.append(top)
    with threadpool_limits(limits=4,user_api='blas'):
        analog = mass_analogs(target,START+284)
    if analog is None:
        emit('CLASS3_ANALOG','ERROR','exact_analog_search_time_limit')
        analog = np.full((len(target),5),-1)
        analog_ok = False
    else:
        analog_ok = True
    tasks = list(zip(target,net_seeds,analog))
    with threadpool_limits(limits=1,user_api='blas'),mp.get_context('fork').Pool(4) as workers:
        seq = collect(workers,tasks,START+338,solve)
    only = [r for r in seq if r[0] in missing]
    missing_total = sum(r>25 for r in truth.values()) if panel_source!='mounted' else sum(r>25 for r in mounted_ranks.values())
    emit('CLASS3_2STEP',f'n_total={len(np_keys)}',f'base_missing25={missing_total}',
         f'vt0_recovers={sum(r[1] for r in seq)}',f'net2step_recovers={sum(r[2] for r in seq)}',
         f'analog2step_recovers={sum(r[3] for r in seq) if analog_ok else "NA"}',
         f'union_new_recovers={sum((r[2] or r[3]) and not r[1] for r in only)}',
         f'median_cands={np.median([r[4] for r in seq]) if seq else 0}',
         f'network_n={len(ix)}',f'evaluated={len(seq)}/{len(target)}',
         f'missing_evaluated={len(only)}',f'unmapped_net_seeds={unmapped}',
         f'mounted_mrr={mounted_base:.6f}',f'panel_mrr={panel_base:.6f}',f'panel_source={panel_source}')


def main():
    global Chem,ExactMolWt,MolFormula,chem,fpnet,derive,POOL,FOLD,TRAIN,PM,PF,PK,PS,PFP,BITS,VTM,VTO,VTX,LP
    from threadpoolctl import threadpool_limits
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    wheel = next(p for p in ROOT.rglob('rdkit-2026.3.3-*.whl') if tag in p.name)
    subprocess.run([sys.executable,'-m','pip','install','-q','--no-index','--no-deps',str(wheel)],check=True,capture_output=True)
    code = next(p for p in ROOT.rglob('fpnet.py') if 'casmi26-v3-models' in p.parts)
    sys.path.insert(0,str(code.parent.parent))
    from casmi import chem,fpnet
    from casmi.derive import derive
    from rdkit import Chem,RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt as ExactMolWt,CalcMolFormula as MolFormula
    import torch
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(4)
    POOL = next(p for p in ROOT.rglob('pool_meta.parquet') if 'casmi26-v2-pool' in p.parts)
    FOLD = next(ROOT.rglob('fpnet_fold0.pt'))
    TRAIN = next(p for p in ROOT.rglob('train.parquet') if 'mass-spectra' in str(p).lower())
    p = pd.read_parquet(POOL,columns=['key','smiles','formula','mass'])
    PM,PF,PK,PS = p.mass.to_numpy(),p.formula.to_numpy(),p.key.to_numpy(),p.smiles.to_numpy()
    PFP = np.load(POOL.with_name('pool_fp.npy'),mmap_mode='r')
    BITS = np.load(POOL.with_name('fp_bits.npy'))
    assert np.array_equal(BITS,np.load(FOLD.with_name('fp_bits.npy')))
    vp = next(p.parent for p in ROOT.rglob('vt_mass.npy') if 'casmi26-vt0' in p.parts)
    VTM,VTO,VTX = [np.load(vp/f'vt_{k}.npy',mmap_mode='r') for k in ('mass','off','smiles')]
    LP = np.load(next(ROOT.rglob('vt_lp_e1.npy')),mmap_mode='r')
    np_keys,n,st = selection()
    torch.set_num_threads(1)
    subscore(np.array([6,12,0,6,0,0,0,0,0,0]),np.array([45.]),np.array([1.]),1)
    with threadpool_limits(limits=1,user_api='blas'),mp.get_context('fork').Pool(4) as workers:
        pool_rows = collect(workers,[(i,False) for i in range(n)],START+130,run_eval)
    report([r for _,r in pool_rows if r],'POOL_TOP30')
    with threadpool_limits(limits=1,user_api='blas'),mp.get_context('fork').Pool(4) as workers:
        order = np.random.default_rng(1515).permutation(n).tolist()
        vt_rows = collect(workers,[(i,True) for i in order],START+175,run_eval)
    report([r for _,r in vt_rows if r],'VT_TOP30')
    emit('COVERAGE',f'pool_attempted={len(pool_rows)}/{n}',f'vt_attempted={len(vt_rows)}/{n}')
    bench2(np_keys,st)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        f=traceback.extract_tb(exc.__traceback__)[-1]
        emit('ERROR',type(exc).__name__,str(exc).replace('\n',' ')[:180],f'{f.name}:{f.lineno}')
    finally:
        emit('RUNTIME',f'{time.monotonic()-START:.2f}s')
