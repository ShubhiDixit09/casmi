from pathlib import Path
import json, hashlib, sys, subprocess
import pandas as pd
import torch

root=Path('/kaggle/input')
def one(name,part):
    paths=[p for p in root.rglob(name) if part in p.parts]
    if len(paths)!=1:raise ValueError(f'{part}/{name}: {paths}')
    return paths[0]
wheels=[p for p in root.rglob('rdkit-2026.3.3-*.whl') if f'cp{sys.version_info.major}{sys.version_info.minor}' in p.name]
subprocess.run([sys.executable,'-m','pip','install','-q','--no-index','--no-deps',str(wheels[0])],check=True)
sys.path.insert(0,str(one('fpnet.py','casmi26-v3-models').parent.parent))
from casmi import chem, fpnet
from rdkit.Chem.Scaffolds import MurckoScaffold
torch.set_num_threads(3)
pooldir=one('pool_meta.parquet','casmi26-v2-pool').parent
fold=one('fpnet_fold0.pt','casmi26-fold-safe-fpnet')
old=json.loads(one('val_split_v2.json','casmi-fpnet-v2-holdout').read_text())
struct=pd.read_parquet(pooldir/'train_structs.parquet',columns=['sid','inchikey14','key','smiles'])
split=pd.read_parquet(fold.with_name('split.parquet'),columns=['sid','fold'])
struct=struct.merge(split,on='sid',how='left',validate='many_to_one')
blocked=set(struct.loc[~struct.fold.isin(['np','hold']),'key'])|set(struct.loc[struct.inchikey14.isin(set(old['np_examples'])|set(old['coconut'])),'key'])
fresh=struct[struct.fold.eq('hold')&~struct.key.isin(blocked)].dropna().drop_duplicates('key').copy()
fresh['draw']=fresh.key.map(lambda x:hashlib.sha256(('consensus-1/'+x).encode()).hexdigest())
fresh=fresh.sort_values('draw').head(512)
if len(fresh)<100:raise ValueError(f'Only {len(fresh)} fresh identities')
train=next(p for p in root.rglob('train.parquet') if 'mass-spectra' in str(p).lower())
cols=['inchikey14','adduct','precursor_mz','ms2_mzs','ms2_normalized_intensities','collision_energy_ev']
obs=pd.read_parquet(train,columns=cols,filters=[('inchikey14','in',fresh.inchikey14.tolist())])
pool=pd.read_parquet(pooldir/'pool_meta.parquet',columns=['key','mass'])
mass=pool.mass.to_numpy()
if np.any(np.diff(mass)<0):raise ValueError('Unsorted candidate pool')
packed=np.load(pooldir/'pool_fp.npy',mmap_mode='r')
bits=np.load(pooldir/'fp_bits.npy')
if not np.array_equal(bits,np.load(fold.with_name('fp_bits.npy'))):raise ValueError('Fingerprint contract mismatch')
bank=fpnet.ModelBank([str(fold)],device='cpu')
items=[]; queries={}
for k,g in obs.groupby('inchikey14'):
    usable=[]
    for row in g.itertuples(index=False):
        ad=row.adduct
        if ad not in chem.ADDUCTS or not np.isfinite(row.precursor_mz) or row.precursor_mz<=0:continue
        mz,it=fpnet.prep_peaks(row.ms2_mzs,row.ms2_normalized_intensities,row.precursor_mz)
        if len(mz)<3:continue
        ce=np.asarray(row.collision_energy_ev,float).reshape(-1)
        ce=ce[np.isfinite(ce)]
        neutral=float(chem.neutral_mass(np.array([row.precursor_mz]),np.array([ad]))[0])
        if not np.isfinite(neutral) or neutral<=0:continue
        item=dict(mz=mz,it=it,prec=row.precursor_mz,adduct_ix=chem.adduct_index(ad),
                  ce=float(ce.mean()) if len(ce) else 0.,ce_known=float(bool(len(ce))),
                  n_merged=1,mode=1. if ad.endswith('+') else -1.)
        usable.append((len(mz),ad,neutral,item))
    usable.sort(key=lambda x:-x[0])
    selected=[];seen=set()
    for _,ad,m,item in usable:
        sig=(ad,round(item['ce'],1),item['ce_known'])
        if sig in seen:continue
        selected.append(dict(adduct=ad,mass=m,index=len(items)));items.append(item);seen.add(sig)
        if len(selected)==8:break
    queries[k]=selected
z=np.concatenate([bank.logits_el(items[i:i+32])[0] for i in range(0,len(items),32)])
keys=pool.key.to_numpy()
records=[]
for row in fresh.itertuples(index=False):
    specs=queries.get(row.inchikey14,[])
    a,b=rank_query(specs,z[[s['index'] for s in specs]],mass,keys,packed,len(bits)) if specs else ([],[])
    def rr(pool):return 1/(1+pool.index(row.key)) if row.key in pool else 0.
    records.append(dict(key=row.key,scaffold=MurckoScaffold.MurckoScaffoldSmiles(smiles=row.smiles) or 'acyclic',
                        n=len(specs),base=rr(a),consensus=rr(b)))
f=pd.DataFrame(records)
f.to_parquet('/kaggle/working/unseen_results.parquet',index=False)
for label,g in [('all',f),('multi',f[f.n>1])]:
    if g.empty:continue
    grouped=g.assign(delta=g.consensus-g.base).groupby('scaffold').delta.agg(['sum','size']).to_numpy()
    ix=np.random.default_rng(984).integers(len(grouped),size=(2000,len(grouped)))
    sums=grouped[ix].sum(axis=1)
    lo,hi=np.quantile(sums[:,0]/sums[:,1],[.025,.975])
    print(f'CONSENSUS|{label}|n={len(g)}|base={g.base.mean():.6f}|model={g.consensus.mean():.6f}|lo={lo:.6f}|hi={hi:.6f}|recall_base={g.base.gt(0).mean():.5f}|recall_model={g.consensus.gt(0).mean():.5f}',flush=True)
