import hashlib
import json
import math
import multiprocessing as mp
import os
import shutil
import signal
import sys
import time
from pathlib import Path
import subprocess

ROOT = Path('/kaggle/input')
WORK = Path('/kaggle/working')
OUT = WORK / 'simnp_scorer_bundle'
TOTAL_STEPS = 70000
LR = 2e-4
START = time.monotonic()
DEADLINE = START + 4.8 * 3600
SEED = 20261203
PROTON = 1.007276
BATCH = 160
HARD = 16

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
import pandas as pd

def emit(*fields):
    print('M30|SCORER|' + '|'.join(map(str, fields)), flush=True)

def locate(name, slug):
    hits = sorted(p for p in ROOT.rglob(name) if slug in p.parts)
    if len(hits) != 1:
        raise RuntimeError(f'Expected one {slug}/{name}: {hits}')
    return hits[0]

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def worker_init():
    from functools import lru_cache
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    rdFingerprintGenerator.GetMorganGenerator = lru_cache(maxsize=4)(rdFingerprintGenerator.GetMorganGenerator)
    rdMolStandardize.TautomerEnumerator = lru_cache(maxsize=1)(rdMolStandardize.TautomerEnumerator)

def fingerprint(item):
    i, smi = item
    try:
        key, _, _, mass, fp = features.structure(smi, nbits=2048)
    except ValueError:
        return i, None, float('nan'), None
    return i, key, mass, np.packbits(fp)

def preprocess(smiles, stop):
    n = len(smiles)
    packed = np.zeros((n, 256), dtype=np.uint8)
    mass = np.full(n, np.nan)
    keys = np.empty(n, dtype=object)
    keys.fill(None)
    with mp.get_context('fork').Pool(processes=os.cpu_count(), initializer=worker_init) as workers:
        for done, (i, key, m, fp) in enumerate(workers.imap_unordered(fingerprint, enumerate(smiles), chunksize=128), 1):
            if time.monotonic() >= stop:
                raise TimeoutError(f'Fingerprint preparation exceeded allocation at {done}/{n}')
            if key is not None:
                packed[i], mass[i], keys[i] = fp, m, key
            if done % 100_000 == 0:
                emit('prep_fp', f'done={done}', f'n={n}')
    return packed, mass, keys

def spectrum(mz, it, prec, adduct, ce):
    peaks, length = features.peaks(mz, it, prec, 96)
    if length < 3:
        raise ValueError('Fewer than three usable peaks')
    meta, ad = features.metadata(prec, adduct, 1 if adduct.endswith('+') else -1, ce)
    return peaks, length, meta, ad

class Cycler:
    def __init__(self, ids, rng):
        self.ids, self.rng = ids, rng
        self.order, self.offset = np.empty(0, dtype=int), 0

    def take(self, count):
        blocks = []
        while count:
            if self.offset == len(self.order):
                self.order = self.rng.permutation(self.ids)
                self.offset = 0
            take = min(count, len(self.order)-self.offset)
            blocks.append(self.order[self.offset:self.offset+take])
            self.offset += take
            count -= take
        return np.concatenate(blocks)

def score_query(net, record, packed):
    x, n, meta, ad = [torch.as_tensor(np.asarray([v]), device='cuda') for v in record]
    z, p = net.encode_spectra(x.float(), n.long(), meta.float(), ad.long())
    f = torch.as_tensor(np.unpackbits(packed, axis=1), device='cuda', dtype=torch.float32)
    return ((net.encode_molecules(f) @ z[0]) / .1 + 2 * (f @ p[0]) / 2048).cpu().numpy()

def zscore(x):
    return (x-x.mean()) / max(float(x.std()), 1e-7)

def evaluation_setup(train, split, asset, fold, pool_path):
    from casmi import chem, fpnet
    np_ids = set(split['np_examples'])
    coco = set(split['coconut'])
    st = pd.read_parquet(pool_path.with_name('train_structs.parquet'), columns=['sid','inchikey14','key']).set_index('inchikey14')
    fs = pd.read_parquet(fold.with_name('split.parquet')).set_index('sid')['fold']
    held = np_ids | {k for k in coco if k in st.index and fs.get(st.loc[k,'sid'],'train') in ('np','hold')}
    cols = ['inchikey14','ingest_lib','adduct','precursor_mz','ms2_mzs',
            'ms2_normalized_intensities','collision_energy_ev','normalized_smiles']
    frame = pd.read_parquet(train, columns=cols, filters=[('inchikey14','in',sorted(held)),('adduct','in',['[M+H]+','[M-H]-'])])
    chosen = {}
    for r in frame.itertuples(index=False):
        k = r.inchikey14
        pri = (r.ingest_lib == 'enveda-np-examples', len(r.ms2_mzs))
        if k in chosen and pri <= chosen[k][0]:
            continue
        prec = float(r.precursor_mz)
        if not np.isfinite(prec) or prec <= 0 or len(r.ms2_mzs)<3:
            continue
        mz,it=fpnet.prep_peaks(r.ms2_mzs,r.ms2_normalized_intensities,prec)
        if len(mz)<3:
            continue
        ce=np.asarray(r.collision_energy_ev if r.collision_energy_ev is not None else [],float).reshape(-1)
        ce=ce[np.isfinite(ce)]
        item=dict(mz=mz,it=it,prec=prec,adduct_ix=chem.adduct_index(r.adduct),
                  ce=float(ce.mean()) if len(ce) else 0.,ce_known=float(bool(len(ce))),n_merged=1,
                  mode=1. if r.adduct.endswith('+') else -1.)
        rec=spectrum(r.ms2_mzs,r.ms2_normalized_intensities,prec,r.adduct,r.collision_energy_ev)
        chosen[k]=(pri,item,r.adduct,str(r.normalized_smiles),rec)
    use = [(k,*chosen[k][1:]) for k in sorted(chosen) if k in st.index]
    assert len(use)==338 and sum(k in np_ids for k,*_ in use)==248, len(use)
    bank = fpnet.ModelBank([str(fold)],device='cuda:1')
    fold0 = bank.logits_el([row[1] for row in use])[0]
    del bank
    torch.cuda.empty_cache()
    table = pd.read_parquet(pool_path, columns=['key','smiles','src','mass'])
    masses = table.mass.to_numpy()
    assert np.all(np.diff(masses)>=0)
    vt_path = locate('vt_mass.npy','casmi26-vt0').parent
    vm, off, data = [np.load(vt_path/f'vt_{k}.npy',mmap_mode='r') for k in ('mass','off','smiles')]
    prior=np.load(locate('vt_lp_e1.npy','casmi26-vtlp'),mmap_mode='r')
    bits=np.load(pool_path.with_name('fp_bits.npy'))
    panels={'COMBINED_FOLD0_UNSEEN':[], 'NP_VT15':[]}

    def make_panel(i, smis, truth):
        packed=[]; keep=[]
        for s, is_true in zip(smis,truth):
            try:
                fp=features.structure(s)[-1]
            except ValueError:
                continue
            packed.append(np.packbits(fp));keep.append(is_true)
        if not packed:
            return i,np.zeros((0,256),dtype=np.uint8),np.zeros(0,dtype=bool)
        return i,np.stack(packed),np.asarray(keep,dtype=bool)

    for i,(key,item,ad,s,rec) in enumerate(use):
        center=item['prec']-(PROTON if ad=='[M+H]+' else -PROTON)
        lo,hi=np.searchsorted(masses,[center*(1-10e-6),center*(1+10e-6)])
        subset=table.iloc[lo:hi]
        if key in coco:
            subset=subset[subset.src>=2]
        truth=subset.key.to_numpy()==st.loc[key,'key']
        panels['COMBINED_FOLD0_UNSEEN'].append(make_panel(i, subset.smiles, truth))
        if key not in np_ids or chem.raw_fingerprint(s) is None:
            continue
        tk=chem.score_key(s)
        if not tk:
            continue
        lo,hi=np.searchsorted(vm,[center*(1-5e-6),center*(1+5e-6)])
        lp=np.asarray(prior[lo:hi],dtype=np.float64).copy()
        lp[~np.isfinite(lp)]=0
        cand,ps,smiles,seen=[],[],[],{tk}
        for j in np.argsort(-lp,kind='stable')[:48]:
            ix=lo+j
            sm=bytes(data[int(off[ix]):int(off[ix+1])]).decode('ascii')
            sk=chem.score_key(sm)
            if not sk or sk in seen:
                continue
            fp=chem.raw_fingerprint(sm)
            if fp is not None:
                cand.append(fp[bits]);ps.append(lp[j]);smiles.append(sm);seen.add(sk)
        if len(cand)<14:
            continue
        scores=np.asarray(cand,dtype=np.float32)@fold0[i]
        short=np.argsort(-(zscore(scores)+.25*np.asarray(ps)),kind='stable')[:14]
        panel=make_panel(i,[s]+[smiles[j] for j in short],[True]+[False]*14)
        assert len(panel[1])==15 and panel[2][0]
        panels['NP_VT15'].append(panel)
    assert len(panels['NP_VT15'])==238, len(panels['NP_VT15'])
    return use, panels

@__import__('contextlib').contextmanager
def eval_mode(model):
    old=model.training
    model.eval()
    try:
        yield
    finally:
        model.train(old)

def evaluate(base, v2, model, use, panels, step, label):
    perm=np.arange(len(use))
    for ad in ('[M+H]+','[M-H]-'):
        p=np.array([i for i,row in enumerate(use) if row[2]==ad])
        perm[p]=np.roll(p,1)
    combined={}
    per_molecule={}
    with eval_mode(model),torch.inference_mode():
        for name, panel in panels.items():
            result=[]
            for i, packed, truth in panel:
                if not np.any(truth):
                    result.append([0]*5)
                    continue
                a=score_query(base,use[i][-1],packed)
                b=score_query(model,use[i][-1],packed)
                blind=score_query(model,use[perm[i]][-1],packed)
                previous=score_query(v2,use[i][-1],packed)
                scores=(a,previous,b,.5*zscore(previous)+.5*zscore(b),blind)
                rates=[]
                for sc in scores:
                    hits=np.flatnonzero(truth[np.argsort(-sc,kind='stable')[:25]])
                    rates.append(1/(int(hits[0])+1) if len(hits) else 0.)
                result.append(rates)
            rr=np.asarray(result)
            predicates={'Combined':np.ones(len(panel),dtype=bool)}
            predicates.update({ad:np.array([use[i][2]==ad for i,*_ in panel]) for ad in ('[M+H]+','[M-H]-')})
            for ad, ids in predicates.items():
                m=rr[ids].mean(0); r=(rr[ids]>0).mean(0)
                names=('v80_solo','v2_solo','v3_solo','ens_v2_v3','blind')
                fields='|'.join(f'{k}={x:.6f},{y:.6f}' for k,x,y in zip(names,m,r))
                print(f'M36|STEP|step={step}|stage={label}|panel={name}|polarity={ad}|n={ids.sum()}|{fields}|delta_spec={m[2]-m[4]:.6f}',flush=True)
                if ad=='Combined':
                    combined[name]=float(m[2])
            keys=np.asarray([use[i][0] for i,*_ in panel],dtype='U32')
            assert len(set(keys))==len(keys)
            per_molecule[name+'_keys']=keys
            per_molecule[name+'_rr']=rr
            per_molecule[name+'_polarity']=np.asarray([use[i][2] for i,*_ in panel],dtype='U12')
            rng_boot=np.random.default_rng(SEED+len(panel))
            samples=rng_boot.integers(0,len(rr),size=(1000,len(rr)))
            for comp,x,y in [('v3_vs_v80',2,0),('v3_vs_v2',2,1),('ens_v2_v3_vs_v2',3,1)]:
                dif=rr[:,x]-rr[:,y]
                lo,hi=np.quantile(dif[samples].mean(axis=1),[.025,.975])
                print(f'M36|BOOT95|step={step}|stage={label}|panel={name}|n={len(rr)}|comparison={comp}|delta={dif.mean():.6f}|lo={lo:.6f}|hi={hi:.6f}',flush=True)
    np.savez_compressed(OUT/f'molecule_rr_{step}_{label}.npz',columns=np.asarray(names),**per_molecule)
    return combined

def run():
    global torch,features
    import torch
    from torch import nn
    from torch.nn import functional as F
    assert torch.cuda.device_count()==2, torch.cuda.device_count()
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    rng=np.random.default_rng(SEED)
    OUT.mkdir(exist_ok=True)
    tag=f'cp{sys.version_info.major}{sys.version_info.minor}'
    wheel=next(p for p in ROOT.rglob('rdkit-2026.3.3-*.whl') if tag in p.name)
    subprocess.run([sys.executable,'-m','pip','install','-q','--no-index','--no-deps',str(wheel)],
                   capture_output=True,check=True,timeout=180)
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    base_cfg=json.loads(BUNDLE_SOURCE['config.json'])
    cfg=dict(base_cfg,width=384,layers=6,heads=8,embedding=384,dropout=.10,weight_decay=.02,seed=SEED,lr=LR)
    for name,content in BUNDLE_SOURCE.items():
        if name in ('config.json','config_used.json'):
            content=json.dumps(cfg,indent=2)+'\n'
        (OUT/name).write_text(content,encoding='utf8')
    sys.path.insert(0,str(OUT))
    import features
    from model import SpectrumCandidateModel
    cfg=json.loads((OUT/'config.json').read_text())
    path=next(p for p in ROOT.rglob('final_model.pt') if 'casmi26-scorer-train-v80' in p.parts and p.parent.name=='casmi_spectrum_model_ours_v80')
    base=SpectrumCandidateModel(base_cfg).to('cuda').eval()
    base.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    v2_paths=[p for p in ROOT.rglob('final_model.pt') if 'casmi26-simnp-scorer-450k-v2' in p.parts and p.parent.name=='simnp_scorer_bundle']
    assert len(v2_paths)==1,v2_paths
    assert sha(v2_paths[0])=='00473a21214871b7a8d51ff225573b607b3e406005c1855e112968822fbf9a8e'
    cfg2=json.loads(v2_paths[0].with_name('config.json').read_text())
    assert [cfg2[k] for k in ('width','layers','heads')]==[256,4,8]
    v2=SpectrumCandidateModel(cfg2).to('cuda').eval()
    v2.load_state_dict(torch.load(v2_paths[0],map_location='cpu',weights_only=True)['state_dict'],strict=True)
    train=locate('train.parquet','enveda-CASMI26-molecule-id-mass-spectra')
    fold=locate('fpnet_fold0.pt','casmi26-fold-safe-fpnet')
    pool=locate('pool_meta.parquet','casmi26-v2-pool')
    code=locate('fpnet.py','casmi26-v3-models').parent.parent
    sys.path.insert(0,str(code))
    split=json.loads(locate('val_split_v2.json','casmi-fpnet-v2-holdout').read_text())
    held=set().union(*(set(v) for v in split.values() if isinstance(v,list) and all(isinstance(k,str) for k in v)))
    assert set(split['np_examples'])|set(split['coconut']) <= held
    spos=locate('sim_meta.parquet','casmi26-sim-coconut-corpus')
    meta=pd.read_parquet(spos,columns=['inchikey14','exact_mass','n_peaks'])
    mass=meta.exact_mass.to_numpy()
    assert len(meta)==250_000 and not set(meta.inchikey14)&held
    cache=locate('sim_morgan2048_packed.npy','casmi26-sim-morgan2048-cache')
    manifest=json.loads((cache.parent/'manifest.json').read_text())
    assert manifest['n_rows']==len(meta) and manifest['parity_mismatches']==0
    assert manifest['packed_sha256']=='5231cc0a1c5d0f9f246a325ccbfed2bcf90cbe3354a79de51af44f8a19189c11'
    assert manifest['sim_meta_sha256']==sha(spos) and manifest['packed_sha256']==sha(cache)
    assert manifest['valid_sha256']==sha(cache.parent/'sim_morgan_valid.npy')
    assert manifest['features_sha256']==sha(OUT/'features.py')
    sim_fp=np.load(cache,mmap_mode='r')
    valid=np.load(cache.parent/'sim_morgan_valid.npy')
    assert sim_fp.shape==(250_000,256) and sim_fp.dtype==np.uint8 and valid.shape==(250_000,)
    pmz,pit=[np.load(spos.with_name(f'sim_{v}.npy'),mmap_mode='r') for v in ('mz','it')]
    neg=locate('sim_neg_src_idx.npy','casmi26-sim-coconut-neg-corpus')
    src,nce,nmz,nit,ncount=[np.load(neg.with_name(f'sim_neg_{v}.npy'),mmap_mode='r') for v in ('src_idx','ce','mz','it','npeaks')]
    assert len(src)==len(np.unique(src))==200_000 and src.min()>=0 and src.max()<len(meta)
    nm=json.loads(neg.with_name('manifest.json').read_text())
    assert nm['train_overlap']==nm['val_overlap']==0 and nm['src_idx_unique']
    cols=['inchikey14','normalized_smiles','adduct','precursor_mz','collision_energy_ev','ms2_mzs','ms2_normalized_intensities']
    frame=pd.read_parquet(train,columns=cols)
    frame=frame.loc[~frame.inchikey14.isin(held)].dropna(subset=['inchikey14','normalized_smiles','adduct','precursor_mz','ms2_mzs','ms2_normalized_intensities'])
    frame=frame[np.isfinite(frame.precursor_mz)&frame.precursor_mz.gt(0)].reset_index(drop=True)
    assert not set(frame.inchikey14)&held
    real_sid, smiles=pd.factorize(frame.normalized_smiles,sort=False)
    real_fp,real_mass,real_keys=preprocess(smiles, min(DEADLINE-3600,START+2*3600))
    real_ids=np.flatnonzero(np.isfinite(real_mass[real_sid]) & ~pd.Series(real_keys[real_sid]).isin(held).to_numpy())
    pos_ids=np.flatnonzero(valid & (meta.n_peaks.to_numpy()>=3))
    neg_ids=np.flatnonzero(valid[src] & (ncount>=3))
    assert min(len(real_ids),len(pos_ids),len(neg_ids))>=BATCH
    real=frame.to_records(index=False)
    struct_fp=np.concatenate((real_fp,sim_fp),axis=0)
    ident=np.concatenate((real_keys,meta.inchikey14.to_numpy()))
    identity_codes=pd.factorize(ident)[0]
    all_mass=np.concatenate((real_mass,mass))
    structural_valid=np.r_[np.isfinite(real_mass) & ~pd.Series(real_keys).isin(held).to_numpy(), valid]
    candidates=np.flatnonzero(structural_valid & np.isfinite(all_mass) & (identity_codes>=0))
    candidates=candidates[np.argsort(all_mass[candidates],kind='stable')]
    sorted_mass=all_mass[candidates]
    lo,hi=np.searchsorted(sorted_mass,all_mass*(1-10e-6)),np.searchsorted(sorted_mass,all_mass*(1+10e-6),side='right')
    loaders=[Cycler(v,rng) for v in (real_ids,pos_ids,neg_ids)]

    def records(loader,count,kind):
        rows=[]; ids=[]
        while len(rows)<count:
            for j in loader.take(count-len(rows)):
                try:
                    if kind==0:
                        r=real[j]; i=int(real_sid[j])
                        rec=spectrum(r.ms2_mzs,r.ms2_normalized_intensities,r.precursor_mz,r.adduct,r.collision_energy_ev)
                    else:
                        i=int(j if kind==1 else src[j]); n=int(meta.n_peaks.iat[i] if kind==1 else ncount[j])
                        mz,it=(pmz[i,:n],pit[i,:n]) if kind==1 else (nmz[j,:n],nit[j,:n])
                        sign=1 if kind==1 else -1
                        rec=spectrum(mz,it,mass[i]+sign*PROTON,'[M+H]+' if kind==1 else '[M-H]-',20. if kind==1 else float(nce[j]))
                        i+=len(real_fp)
                except ValueError:
                    continue
                rows.append(rec);ids.append(i)
        return rows,ids

    class TrainNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.model=SpectrumCandidateModel(cfg)
        def forward(self,x,n,m,ad,fp):
            z,p=self.model.encode_spectra(x,n,m,ad)
            b,k,f=fp.shape
            h=self.model.encode_molecules(fp.reshape(b*k,f)).reshape(b,k,-1)
            return z,p,h

    def batch_step(polish, step):
        if polish:
            pos=15 if step%5 in (0,1) else 14
            counts=(136,pos,24-pos)
        else:
            counts=(88,40,32)
        parts=[records(loaders[k],count,k) for k,count in enumerate(counts)]
        recs=sum((v[0] for v in parts),[])
        ids=np.asarray(sum((v[1] for v in parts),[]))
        hard=np.repeat(ids[:,None],HARD,axis=1)
        mask=np.zeros(hard.shape,dtype=bool)
        for j,i in enumerate(ids):
            window=candidates[lo[i]:hi[i]]
            window=window[identity_codes[window]!=identity_codes[i]]
            if len(window):
                sample=rng.choice(window,min(HARD,len(window)),replace=False)
                hard[j,:len(sample)]=sample; mask[j,:len(sample)]=True
        matrix=np.column_stack((ids,hard))
        tensors=[torch.as_tensor(np.stack(v),device='cuda') for v in zip(*recs)]
        fp=torch.as_tensor(np.unpackbits(struct_fp[matrix],axis=-1),device='cuda',dtype=torch.float32)
        labels=torch.arange(BATCH,device='cuda')
        ident_t=torch.as_tensor(identity_codes[ids],device='cuda')
        dup=ident_t[:,None].eq(ident_t[None,:]) & ~torch.eye(BATCH,dtype=torch.bool,device='cuda')
        with torch.autocast('cuda',dtype=torch.float16):
            z,p,h=net(tensors[0].float(),tensors[1].long(),tensors[2].float(),tensors[3].long(),fp)
        z,p,h=z.float(),p.float(),h.float()
        cosine=(z@h[:,0].T/.1).masked_fill(dup,-torch.inf)
        local=(torch.einsum('bd,bkd->bk',z,h[:,1:])/.1).masked_fill(~torch.as_tensor(mask,device='cuda'),-torch.inf)
        return F.cross_entropy(torch.cat((cosine,local),dim=1),labels)+2*F.binary_cross_entropy_with_logits(p,fp[:,0])

    use,panels=evaluation_setup(train,split,code,fold,pool)
    emit('data',f'real_unique={len(smiles)}',f'pos_valid={len(pos_ids)}',f'neg_valid={len(neg_ids)}','holdout_overlap=0')
    net=nn.DataParallel(TrainNet().to('cuda'))
    opt=torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=.02)
    scaler=torch.amp.GradScaler('cuda')
    t=time.monotonic()
    steps=0
    total=TOTAL_STEPS
    stop=START+4.5*3600
    best={'COMBINED_FOLD0_UNSEEN':-float('inf'),'NP_VT15':-float('inf')}
    files={'COMBINED_FOLD0_UNSEEN':'best_combined.pt','NP_VT15':'best_npvt15.pt'}

    def export(filename):
        path=OUT/filename
        model=net.module.model
        torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'step':steps},path)
        fresh=SpectrumCandidateModel(cfg)
        fresh.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict'],strict=True)
        print(f'M36|SHA256|file={filename}|step={steps}|sha256={sha(path)}|strict=True',flush=True)
        return path

    def assess(label):
        scores=evaluate(base,v2,net.module.model,use,panels,steps,label)
        for panel,score in scores.items():
            if score>best[panel]:
                export(files[panel])
                best[panel]=score

    phase=math.floor(total*.9)
    bench_start=None
    while steps<total and time.monotonic()<stop:
        if steps==250:
            bench_start=time.monotonic()
        if steps==1500 and bench_start is not None:
            sec_per_step=(time.monotonic()-bench_start)/1250
            remaining=max(0.,stop-time.monotonic()-300.)
            total=min(TOTAL_STEPS,max(steps+1,steps+int(.97*remaining/max(sec_per_step,1e-6))))
            phase=math.floor(total*.9)
            print(f'M36|PLAN|target={TOTAL_STEPS}|planned={total}|cotrain_boundary={phase}|steps_s={1/sec_per_step:.3f}',flush=True)
        opt.param_groups[0]['lr']=LR*((steps+1)/2000 if steps<2000 else .5*(1+math.cos(math.pi*(steps-2000)/(total-2000))))
        opt.zero_grad(set_to_none=True)
        loss=batch_step(steps>=phase,steps-phase)
        if not torch.isfinite(loss):
            raise RuntimeError(f'Non-finite loss at step {steps}')
        scaler.scale(loss).backward()
        scaler.step(opt);scaler.update()
        steps+=1
        if steps==phase:
            export('cotrain_model.pt')
        if steps in (20000,40000,60000):
            assess('curve')
    assert steps>0
    if steps<total:
        print(f'M36|GUARD|steps={steps}|target={total}|polish_steps={max(0,steps-phase)}',flush=True)
    export('final_model.pt')
    assess('final')
    names=['final_model.pt','best_combined.pt','best_npvt15.pt','config.json','config_used.json','model.py','features.py']
    if (OUT/'cotrain_model.pt').is_file():
        names.append('cotrain_model.pt')
    else:
        print(f'M36|NOTE|co-train checkpoint unavailable: stopped before step {phase}',flush=True)
    manifest=dict(sha256={name:sha(OUT/name) for name in names},strict_state_dict=True,steps=steps,
                  holdout_overlap=0,cache_sha256=manifest['packed_sha256'],wall_s=time.monotonic()-START)
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    assert time.monotonic()<DEADLINE
    emit('DONE',f'steps={steps}',f'wall_s={manifest["wall_s"]:.2f}',f'final_sha256={manifest["sha256"]["final_model.pt"]}')

def wall_timeout(signum, frame):
    raise TimeoutError('4.8-hour scorer wall guard reached')

if __name__=='__main__':
    signal.signal(signal.SIGALRM,wall_timeout)
    signal.alarm(int(4.8*3600))
    try:
        run()
    finally:
        signal.alarm(0)

