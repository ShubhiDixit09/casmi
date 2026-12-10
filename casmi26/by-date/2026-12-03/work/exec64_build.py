from pathlib import Path
import json,ast,re
r=Path('casmi26_gold')
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,x):p.write_text(json.dumps(x),encoding='utf8')
def cell(s):
    compile(s,'<M64>','exec')
    return dict(cell_type='code',source=s,metadata={},outputs=[],execution_count=None)
base=r/'m63_stage2_parity'
n=load(base/'notebook.ipynb')
body=n['cells'][1]['source']
ad='casmi26-m63-stage2-parity-export-cpu'
manifest='765b1634226e5a20090fdcdd46dc98a3bf1a8a2e4e92feefb0b0650b4ea4448c'
pins=f'''
bundle=one('live_feature_contract.json','{ad}').parent
receipt=bundle/'manifest.json'
if hashlib.sha256(receipt.read_bytes()).hexdigest()!='{manifest}':
    raise ValueError('Bundle manifest hash mismatch')
hashes=json.loads(receipt.read_text())
if len(hashes)!=12:
    raise ValueError('Expected 12 bundle files')
for name,sha in hashes.items():
    p=bundle/name
    if p.parent!=bundle or hashlib.sha256(p.read_bytes()).hexdigest()!=sha:
        raise ValueError(f'Bundle pin mismatch {{name}}')
'''
prefix=body[body.index("\nwheel="):body.index('work=Path(')]
prefix=prefix.replace("from rdkit import Chem,rdBase","from rdkit import Chem,rdBase\nfrom rdkit.Chem import rdMolDescriptors")
f0=load(r/'exec60_formula/notebook.ipynb')['cells'][1]['source']
helpers=f0[f0.index('MAX_QUERIES=None'):f0.index('\narms={k:{}')]
tail=(r/'m57_facs_vs_sdr_cpu_cv/benchmark.py').read_text(encoding='utf-8-sig').split('def assess(')[0]
run='''
import lightgbm as lgb
from catboost import CatBoostRanker
from sklearn.model_selection import GroupKFold
sys.path.insert(0,str(bundle))
from stage2_live_features import transform,ELEMENTS
from functools import lru_cache
from collections import Counter

@lru_cache(maxsize=None)
def molecule(smiles):
    m=Chem.MolFromSmiles(smiles)
    if m is None: return None,''
    counts=Counter(a.GetSymbol() for a in Chem.AddHs(m).GetAtoms())
    formula=tuple(counts[e] for e in ELEMENTS) if not counts.keys()-set(ELEMENTS) else None
    return formula,rdMolDescriptors.CalcMolFormula(m)

d=f.sort_values(['query_id','base_rank'],kind='stable').reset_index(drop=True)
d['formula']=d.smiles.map(lambda s:molecule(s)[0])
# Reproduce M63 fold assignment on the full candidate table. Each query uses
# only its held-out models. Recompute features on the actual top-25 pool.
fold_for={}
for i,(_,val) in enumerate(GroupKFold(5).split(d,groups=d.truth)):
    for q in d.query_id.iloc[val].unique():
        if q in fold_for: raise ValueError(f'Query assigned to multiple folds: {q}')
        fold_for[q]=i
models=[(lgb.Booster(model_file=str(bundle/f'lgb_f{i}.txt')),CatBoostRanker().load_model(str(bundle/f'cat_f{i}.cbm'))) for i in range(5)]

def z(v):
    v=np.asarray(v,dtype=float)
    return (v-v.mean())/max(float(v.std()),1e-8)

def h1(h,prefix,w,dual,threshold,locked_weight=None):
    s=h.iloc[0]
    if not dual and bool(s.has_negative_spectrum): return h
    lock=float(s[prefix+'direct_lib_sim'])>=threshold
    weight=locked_weight if lock and locked_weight is not None else w
    order=np.arange(len(h))
    for _,g in h.groupby('formula',dropna=True,sort=False):
        ids=g.index.to_numpy()
        if lock: ids=ids[ids!=0]
        cols=[prefix+'ice_cos',prefix+'glacier_cos']
        ids=ids[np.isfinite(h.loc[ids,cols]).all(axis=1).to_numpy()]
        if len(ids)<2:continue
        a,b=h.loc[ids,cols].to_numpy().T
        score=1/(ids+1)+weight*.5*(z(a)+z(b))
        order[ids]=ids[np.argsort(-score,kind='stable')]
    return h.iloc[order].reset_index(drop=True)

def fiora(h,prefix):
    if float(h.fragment_sign.iloc[0])>=0:return h
    scores=h[prefix+'fiora_cos'].to_numpy()[1:]
    ix=np.flatnonzero(np.isfinite(scores))+1
    if len(ix)<2:return h
    order=np.arange(len(h))
    order[ix]=ix[np.argsort(-(-1.5*np.log(ix+1)+.40*z(scores[ix-1])),kind='stable')]
    return h.iloc[order].reset_index(drop=True)

def clean(h,prefix):
    s=h.iloc[0]; blind=bool(prefix)
    mass=float(s.blind_donor_mass if blind else s.neutral_mass)
    sign=1 if s.fragment_sign>0 else -1
    prec=mass+sign*1.007276 if blind else float(s.precursor_mz)
    spec=pd.DataFrame([dict(adduct='[M+H]+' if sign>0 else '[M-H]-',precursor_mz=prec,ms2_mzs=s[prefix+'mz'],ms2_normalized_intensities=s[prefix+'intensity'])])
    if float(s[prefix+'direct_lib_sim'])<.90:
        smiles=h.smiles.tolist()
        scores,strength=nlc_scores(_nlc_spectra(spec),smiles)
        if scores is not None:
            ordered,_=nlc_rerank(smiles,scores,strength,protect=True)
            h=h.iloc[[smiles.index(x) for x in ordered]].reset_index(drop=True)
    order=evidence_order([molecule(sm)[1] for sm in h.smiles],mass)
    return h.iloc[order].reset_index(drop=True)

def sdr(h,prefix):
    keys=h.key.tolist()
    scores=dict(zip(keys,zip(h[prefix+'base_neural'],h[prefix+'v3'])))
    ordered=order_tail(keys,scores,'SDR',0.,0.,set(),{})
    return h.iloc[[keys.index(k) for k in ordered]].reset_index(drop=True)

def s2(h,prefix,q):
    a,b=models[fold_for[q]]
    x=transform(h,blind=bool(prefix))
    scores=.5*(pd.Series(a.predict(x)).rank(pct=True).to_numpy()+pd.Series(b.predict(x)).rank(pct=True).to_numpy())
    if not np.isfinite(scores).all():raise ValueError(f'Nonfinite S2 scores for {q}')
    if float(h[prefix+'direct_lib_sim'].iloc[0])>=.90:
        scores[0]=np.inf
    return h.iloc[np.argsort(-scores,kind='stable')]

names=['Base','M1_chained','N1_chained','S2_chained']
results={}
for q,g in d.groupby('query_id',sort=False):
    views=[]
    for blind in (False,True):
        if blind and q not in paired:break
        prefix='blind_' if blind else ''
        h=(g.sort_values('blind_base_neural',ascending=False,kind='stable') if blind else g).head(25).reset_index(drop=True)
        m=fiora(h1(h,prefix,.25,False,.80,.20),prefix)
        nn=sdr(fiora(h1(clean(h,prefix),prefix,1.,True,.90),prefix),prefix)
        ss=s2(nn,prefix,q)
        truth=h.truth.iloc[0]
        views.append([next((1/(i+1) for i,k in enumerate(t.key) if k==truth),0.) for t in (h,m,nn,ss)])
    results[q]=views
rng=np.random.default_rng(64)
for cohort,ids in [('ALL_338',COHORT_KEYS),('NP_238',NP_KEYS),('NON_NP_100',sorted(set(COHORT_KEYS)-set(NP_KEYS)))]:
    ids=sorted(ids)
    real=np.asarray([results[q][0] if q in results else [0.]*4 for q in ids])
    bp=[q for q in ids if q in paired]
    br=np.asarray([results[q][0] for q in bp])
    bl=np.asarray([results[q][1] for q in bp])
    draws=rng.integers(len(ids),size=(1000,len(ids)))
    for i in range(1,4):
        delta=real[:,i]-real[:,0]; prev=real[:,i]-real[:,i-1]
        lo,hi=np.quantile(delta[draws].mean(1),[.025,.975])
        plo,phi=np.quantile(prev[draws].mean(1),[.025,.975])
        print(f'M64_CHAIN|cohort={cohort}|arm={names[i]}|n={len(ids)}|base_mrr25={real[:,0].mean():.6f}|mrr25={real[:,i].mean():.6f}|blind_n={len(bp)}|blind_mrr25={bl[:,i].mean():.6f}|delta_spec={(br[:,i]-bl[:,i]).mean():.6f}|rescues={(delta>0).sum()}|damages={(delta<0).sum()}|boot95_lo={lo:.6f}|boot95_hi={hi:.6f}|prev={names[i-1]}|prev_delta={prev.mean():.6f}|prev_lo={plo:.6f}|prev_hi={phi:.6f}',flush=True)
'''
n['cells']=[cell(n['cells'][0]['source']+pins),cell(prefix+'\n'+helpers+'\n'+tail+'\n'+run)]
d=r/'m64_chained_cpu';d.mkdir(exist_ok=True)
save(d/'notebook.ipynb',n)
m=load(base/'kernel-metadata.json')
m.update(id='krishnaanchal/casmi26-m64-chained-n1-vs-s2-cpu',title='casmi26-m64-chained-n1-vs-s2-cpu')
m['kernel_sources'].append('krishnaanchal/'+ad)
save(d/'kernel-metadata.json',m)
# Independently verify the deployment mounts and all bundle artifacts.
p=r/'exec62_n1_preflight'
pn=load(p/'notebook.ipynb')
ps=pn['cells'][0]['source']
bundle_pre=pins.replace("bundle=one('live_feature_contract.json','"+ad+"').parent",f"bundle=_pf_file(_pf_mount('krishnaanchal','{ad}','notebooks'),'live_feature_contract.json').parent")
ps=ps.replace('elapsed=time.monotonic()-_pf_start',bundle_pre+'\nelapsed=time.monotonic()-_pf_start').replace('elapsed>=30','elapsed>=15').replace('exceeded 30','exceeded 15').replace('SUBN1_PREFLIGHT_PASS','SUBS2_PREFLIGHT_PASS bundle_sha256=12/12')
pn['cells']=[cell(ps)]
pd=r/'exec64_s2_preflight';pd.mkdir(exist_ok=True)
save(pd/'notebook.ipynb',pn)
pm=load(p/'kernel-metadata.json')
pm.update(id='krishnaanchal/casmi26-sub-s2-exec64-cpu-preflight',title='casmi26-sub-s2-exec64-cpu-preflight')
pm['kernel_sources'].append('krishnaanchal/'+ad)
save(pd/'kernel-metadata.json',pm)
