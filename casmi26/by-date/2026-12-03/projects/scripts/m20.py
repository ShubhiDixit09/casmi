import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import numpy as np
import pandas as pd
import torch

ROOT = Path('/kaggle/input')
WORK = Path('/kaggle/working')
START = time.monotonic()


def emit(*parts):
    print('M20|'+'|'.join(map(str,parts)),flush=True)


def checkpoint(name, folder, expected=None):
    f = next(p for p in ROOT.rglob(name) if folder in p.parts)
    if expected:
        with f.open('rb') as h:
            assert hashlib.file_digest(h,'sha256').hexdigest()==expected
    return str(f)


def queries(train, keys, n=None):
    cols = ['inchikey14','ingest_lib','adduct','precursor_mz','ms2_mzs','ms2_normalized_intensities','collision_energy_ev']
    frame = pd.read_parquet(train,columns=cols,filters=[('inchikey14','in',sorted(keys)),('adduct','in',['[M+H]+','[M-H]-'])])
    best = {}
    for r in frame.itertuples(index=False):
        key = r.inchikey14
        priority = (r.ingest_lib=='enveda-np-examples',len(r.ms2_mzs))
        if key in best and priority<=best[key][0]:
            continue
        prec = float(r.precursor_mz)
        if not np.isfinite(prec) or prec<=0 or len(r.ms2_mzs)<3:
            continue
        mz,it = fpnet.prep_peaks(r.ms2_mzs,r.ms2_normalized_intensities,prec)
        if len(mz)<3:
            continue
        ce = np.asarray(r.collision_energy_ev if r.collision_energy_ev is not None else [],float).reshape(-1)
        ce = ce[np.isfinite(ce)]
        pos = r.adduct=='[M+H]+'
        item = dict(mz=mz,it=it,prec=prec,adduct_ix=chem.adduct_index(r.adduct),
                    ce=float(ce.mean()) if len(ce) else 0.,ce_known=float(bool(len(ce))),
                    n_merged=1,mode=1. if pos else -1.)
        best[key] = priority,item
    use = sorted(best) if n is None else [k for k in keys if k in best][:n]
    if n is not None:
        assert len(use)==n,len(use)
    return use,[best[k][1] for k in use]


def projection(z,anchor):
    return (z-z.mean(axis=1,keepdims=True))*(anchor.std(axis=1,keepdims=True)/
            np.maximum(z.std(axis=1,keepdims=True),1e-8))+anchor.mean(axis=1,keepdims=True)


def main():
    global chem,fpnet
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    wheel = next(p for p in ROOT.rglob('rdkit-2026.3.3-*.whl') if tag in p.name)
    subprocess.run([sys.executable,'-m','pip','install','-q','--no-index','--no-deps',str(wheel)],check=True,capture_output=True)
    code = next(p for p in ROOT.rglob('fpnet.py') if 'casmi26-v3-models' in p.parts)
    sys.path.insert(0,str(code.parent.parent))
    from casmi import fpnet,chem
    files = {
        'A':checkpoint('fpnet_0.pt','casmi26-v3-models'),
        'B':checkpoint('fpnet_1.pt','casmi26-v3-models'),
        'fold0':checkpoint('fpnet_fold0.pt','casmi26-fold-safe-fpnet'),
        'e1':checkpoint('fpnet_full1.pt','casmi26-fpnet-full1'),
        's1':checkpoint('fpnet_simnp_final.pt','casmi-fpnet-simnp-holdout','1bac617ef8498f5879be8289bccd4ccaa15b7b435dc3974136f93ad76431b0ee'),
        's2':checkpoint('fpnet_simnp_s2_best.pt','casmi-fpnet-simnp-s2','26697878391a50690446c84f9f1ec41dad80b8be12502a593c26faed2791ac46')}
    def run(items):
        result = {}
        for k,f in files.items():
            bank = fpnet.ModelBank([f],device='cuda')
            result[k] = np.concatenate([bank.logits_el(items[i:i+48])[0] for i in range(0,len(items),48)])
            del bank
        result['pub'] = (result['A']+result['B']+result['fold0'])/3.
        result['sim'] = .5*(result['s1']+result['s2'])
        return result

    train = next(p for p in ROOT.rglob('train.parquet') if 'mass-spectra' in str(p).lower())
    poolfile = next(p for p in ROOT.rglob('pool_meta.parquet') if 'casmi26-v2-pool' in p.parts)
    st = pd.read_parquet(poolfile.with_name('train_structs.parquet'),columns=['sid','inchikey14','key'])
    km = st.set_index('inchikey14')
    split = json.loads(next(ROOT.rglob('val_split_v2.json')).read_text())
    fs = pd.read_parquet(Path(files['fold0']).with_name('split.parquet')).set_index('sid')['fold']
    np_keys = set(split['np_examples'])
    coco = {k for k in split['coconut'] if fs.get(km.loc[k,'sid'],'train') in ('hold','np')}
    held = set().union(*(split[x] for x in ('np_examples','coconut','excluded_aliases')))
    bad_keys = set(st.loc[st.inchikey14.isin(held),'key'])
    good = st.loc[~st.inchikey14.isin(held)&~st.key.isin(bad_keys),'inchikey14'].to_numpy()
    fit = np.random.default_rng(20).choice(good,2300,replace=False).tolist()
    fit_ids,fit_items = queries(train,fit,1000)
    assert not held.intersection(fit_ids)
    t = time.monotonic()
    train_z = run(fit_items)
    params = {}
    for anc in ('pub','e1','fold0'):
        x,y = train_z['sim'],train_z[anc]
        gamma = np.clip(y.std(0)/(x.std(0)+1e-4),.5,100.)
        params[anc+'_gamma'] = gamma
        params[anc+'_beta'] = y.mean(0)-gamma*x.mean(0)
    np.savez(WORK/'simnp_bitcal.npz',**params)
    emit('FIT','n=1000','holdout_overlap=0',f'secs={time.monotonic()-t:.2f}')
    ids,items = queries(train,np_keys|coco)
    assert len(ids)==338 and sum(k in np_keys for k in ids)==248,len(ids)
    z = run(items)
    p = pd.read_parquet(poolfile,columns=['key','mass','src'])
    pm,pk,ps = p.mass.to_numpy(),p.key.to_numpy(),p.src.to_numpy()
    packed = np.load(poolfile.with_name('pool_fp.npy'),mmap_mode='r')
    arms = []
    for name in ('pub','e1','fold0'):
        a = z[name]
        alpha = .35/1.5
        scale = 1.5 if name=='pub' else 1.
        arms += [(name,'BASE',0.,scale*a),
                 (name,'RAW_SUBH',alpha,scale*((1-alpha)*a+alpha*z['s1']))]
        x = z['sim']
        bit = x*params[name+'_gamma']+params[name+'_beta']
        for alpha in (.25,.40,.55):
            arms += [(name,'METH_A_SPEC',alpha,scale*projection((1-alpha)*a+alpha*x,a)),
                     (name,'METH_B_BIT',alpha,scale*projection((1-alpha)*a+alpha*bit,a))]
    n = len(arms)
    logits = torch.as_tensor(np.stack([x[-1] for x in arms],axis=2),device='cuda')
    rr, recall, tops, spread, absolute, gap = (np.zeros((len(ids),n),np.float64) for _ in range(6))
    valid = np.zeros(len(ids),bool)
    for i,(k,s) in enumerate(zip(ids,items)):
        m = s['prec']-s['mode']*1.007276
        lo,hi = np.searchsorted(pm,[m*(1-10e-6),m*(1+10e-6)])
        rows = np.arange(lo,hi)
        if k in coco:
            rows = rows[ps[rows]>=2]
        if not len(rows):
            continue
        valid[i] = True
        f = fpnet.unpack_gpu(torch.as_tensor(packed[rows],device='cuda'),10226)
        vals = (f@logits[i]).cpu().numpy()
        order = np.argsort(-vals,axis=0,kind='stable')
        hits = pk[rows[order[:25]]]==km.loc[k,'key']
        ranks = hits.argmax(0)+1
        recall[i] = hits.any(0)
        rr[i] = np.where(hits.any(0),1/ranks,0.)
        tops[i] = vals[order[0],np.arange(n)]
        spread[i] = vals.std(0)
        absolute[i] = tops[i]>600
        if len(rows)>1:
            gap[i] = tops[i]-vals[order[1],np.arange(n)]>150
    np_mask = np.array([k in np_keys for k in ids])
    for i,(anc,method,alpha,_) in enumerate(arms):
        emit('FOLD0_CHECK' if anc=='fold0' else 'CAL',f'anc={anc}',f'method={method}',
             f'alpha={alpha:.6f}',f'mrr338={rr[:,i].mean():.6f}',f'r25_338={recall[:,i].mean():.6f}',
             f'mrr_np248={rr[np_mask,i].mean():.6f}',f'top1_mean={tops[valid,i].mean():.6f}',
             f'spread={spread[valid,i].mean():.6f}',f'pct_gt600={100*absolute[valid,i].mean():.6f}',
             f'pct_m150={100*gap[valid,i].mean():.6f}')
    emit('RUNTIME',f'{time.monotonic()-START:.2f}s',f'nonempty_windows={valid.sum()}/338','gate_scope=pool')


try:
    main()
except Exception as exc:
    import traceback
    frm=traceback.extract_tb(exc.__traceback__)[-1]
    emit('ERROR',type(exc).__name__,str(exc).replace('\n',' ')[:180],f'{frm.name}:{frm.lineno}')
