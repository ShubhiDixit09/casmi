from pathlib import Path
import ast,json
r=Path('casmi26_gold')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def cell(s):
 compile(s,'<job4>','exec')
 if any(isinstance(x,ast.Assert) for x in ast.walk(ast.parse(s))):raise ValueError('bare assert')
 return dict(cell_type='code',source=s,metadata={},outputs=[],execution_count=None)
n=read(r/'m64_chained_cpu/notebook.ipynb')
pre=n['cells'][0]['source'].split("\nbundle=one(")[0]
pre+='''
import importlib.util
assets='casmi26-attributed-v4g-reproduction-assets'
gl=one('gl_runner.py',assets).parent
ice=one('ice_runner.py',assets).parent
train=one('train.parquet','enveda-CASMI26-molecule-id-mass-spectra')
wheel=one('rdkit-2026.3.3-cp313-cp313-manylinux_2_28_x86_64.whl','rdkit-2026-3-3-wheel')
for path,sha in [(gl/'ckpt/glacier.pt','9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12'),(wheel,'9a21f96d92c434c32a4c0d1cc6ebde5f0e57ddbbf24cbfbfd085a3a80e1ceab3')]:
    with path.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=sha:raise ValueError(f'SHA mismatch {path}')
for name in ('torch','numpy','pandas','pyarrow','scipy'):
    if importlib.util.find_spec(name) is None: raise ImportError(name)
print(f'JOB4_PREFLIGHT_PASS secs={time.monotonic()-t0:.2f} rows={len(f)} paired={len(paired)}',flush=True)
'''
s=n['cells'][1]['source']
helpers=s[s.index('MAX_QUERIES=None'):s.index('import lightgbm as lgb')]
hm=Path('work/exec61_m1_worker.py').read_text()
funcs=['sha','gl_input','launch_model','simulator_rdkit_wheel','_claw_preseed_site','same_formula_isomer_rerank']
h='\n\n'.join(ast.get_source_segment(hm,x) for x in ast.parse(hm).body if isinstance(x,ast.FunctionDef) and x.name in funcs)
h=h.replace("'--device','cuda'","'--device','cuda'") 
chain=s[s.index('def z(v):'):s.index('def s2(h,prefix,q):')]
chain=chain[chain.index('def z(v):'):]
run='''
import glob, math, os, shutil, traceback
from functools import lru_cache
from rdkit.Chem import rdMolDescriptors
WORK=Path('/kaggle/working')
DEADLINE=time.monotonic()+2100
PROTON=1.007276
subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','-q',str(wheel)],check=True,timeout=90)
from rdkit import Chem,rdBase
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
if rdBase.rdkitVersion!='2026.03.3':raise ValueError('RDKit version mismatch')
@lru_cache(maxsize=50000)
def molecule(s):
    m=Chem.MolFromSmiles(s)
    form=rdMolDescriptors.CalcMolFormula(m) if m is not None else ''
    return form,form

columns=['inchikey14','normalized_smiles','adduct','precursor_mz','collision_energy_ev','ms2_mzs','ms2_normalized_intensities']
adducts=['[M+H]+','[M+Na]+','[M+NH4]+','[M-H2O+H]+']
real=pd.read_parquet(train,columns=columns,filters=[('inchikey14','in',COHORT_KEYS),('adduct','in',adducts)])
donor_smiles=sorted(set(f.loc[f.query_id.isin(paired),'blind_donor_smiles'].dropna())-{''})
donors=pd.read_parquet(train,columns=columns,filters=[('normalized_smiles','in',donor_smiles),('adduct','in',adducts)])
taut=rdMolStandardize.TautomerEnumerator()
@lru_cache(maxsize=None)
def ident(s):
    m=Chem.MolFromSmiles(s)
    return Chem.MolToInchiKey(taut.Canonicalize(m))[:14] if m is not None else None
held=pd.read_parquet(train,columns=['normalized_smiles'],filters=[('inchikey14','in',HOLDOUT)])
blocked=set(HOLDOUT)|{ident(s) for s in held.normalized_smiles.dropna().unique()}
donors=donors[~donors.inchikey14.isin(HOLDOUT)&~donors.normalized_smiles.map(ident).isin(blocked)]
rg={q:g for q,g in real.groupby('inchikey14',sort=False)}
dg={q:g for q,g in donors.groupby('normalized_smiles',sort=False)}
def spectra(g):
    result=[]
    for r in g.head(16).itertuples(index=False):
        mz,it=np.asarray(r.ms2_mzs,float),np.asarray(r.ms2_normalized_intensities,float)
        if mz.ndim!=1 or it.shape!=mz.shape:continue
        good=np.isfinite(mz)&np.isfinite(it)&(mz>0)&(it>0)
        if good.sum()<3 or not np.isfinite(r.precursor_mz):continue
        ce=np.asarray(r.collision_energy_ev,float).reshape(-1)
        result.append(dict(mz=mz[good].tolist(),it=it[good].tolist(),prec=float(r.precursor_mz),
            adduct=r.adduct,mode='positive',ce_ev=ce[np.isfinite(ce)].tolist(),
            instrument='timsTOF',instrument_type='timsTOF'))
    return result

pools={}
requests={'AS355':[],'H1N1':[]}
for q,g in f.groupby('query_id',sort=False):
    for blind in (False,True):
        if blind and q not in paired:continue
        h=(g.sort_values('blind_base_neural',ascending=False,kind='stable') if blind else g.sort_values('base_rank',kind='stable')).head(25).reset_index(drop=True).copy()
        h['formula']=h.smiles.map(lambda x:molecule(x)[0])
        prefix='blind_' if blind else ''
        mid=q+('_blind' if blind else '')
        pools[mid]=(q,blind,h)
        group=dg.get(h.blind_donor_smiles.iloc[0]) if blind else rg.get(q)
        if group is None:continue
        if blind:
            neutral=h.blind_donor_mass.iloc[0]
            shifts={'[M+H]+':1.007276,'[M+Na]+':22.989218,'[M+NH4]+':18.033823,'[M-H2O+H]+':-17.003289}
            m=group.precursor_mz-group.adduct.map(shifts)
            group=group[(m-neutral).abs()<=max(.005,neutral*1e-5)]
        scans=spectra(group)
        as355=[o for o in scans if o['adduct'] in ('[M+H]+','[M+Na]+')]
        hn=gl_input(scans)
        covered=h.groupby('formula').formula.transform('size').ge(2)&h[prefix+'ice_cos'].notna()
        candidates=h.loc[covered,'smiles'].tolist()
        if len(candidates)<2 or not as355 or not hn:continue
        for policy,sp in [('AS355',as355),('H1N1',hn)]:
            requests[policy].append(dict(mid=mid,cands=candidates,spectra=sp))
if not requests['AS355']:raise ValueError('No paired policy requests')
print(f'M66_AS355|REQUESTS|paired={len(requests["AS355"])}',flush=True)
site=str(WORK/'job4_ice_site')
_claw_preseed_site(str(ice),site)
maps={}
for policy in ('H1N1','AS355'):
    budget=max(1,int((DEADLINE-time.monotonic()-30)/(2 if policy=='H1N1' else 1)))
    maps[policy],_=launch_model(policy,gl,gl/'gl_runner.py',requests[policy],site,ice/'wheels',budget)
rows=[]; all_results={}
for mid,(q,blind,h) in pools.items():
    pref='blind_' if blind else ''
    truth=h.truth.iloc[0]
    pair={policy:pd.Series(h.smiles.map(maps[policy].get(mid,{})),dtype=float) for policy in maps}
    common=np.isfinite(pair['H1N1'])&np.isfinite(pair['AS355'])
    values=[]
    for policy in ('H1N1','AS355'):
        raw=h.copy()
        raw[pref+'glacier_cos']=pair[policy].where(common)
        for i in np.flatnonzero(common):
            rows.append(dict(query_id=q,blind=blind,smiles=h.smiles.iloc[i],policy=policy,glacier_cos=pair[policy].iloc[i]))
        arms=(h1(raw,pref,1.,True,.90),h1(raw,pref,1.,True,float('inf')),
              sdr(fiora(h1(clean(raw,pref),pref,1.,True,.90),pref),pref))
        values.append([next((1/(j+1) for j,k in enumerate(g.key) if k==truth),0.) for g in arms])
    all_results[q,blind]=values
pd.DataFrame(rows).to_parquet(WORK/'as355_glacier_scores.parquet',index=False)
rng=np.random.default_rng(66)
for label,keys in [('ALL_338',COHORT_KEYS),('NP_238',NP_KEYS),('NON_NP_100',sorted(set(COHORT_KEYS)-set(NP_KEYS)))]:
    ids=sorted(keys); bs=[q for q in ids if q in paired]
    real=np.array([all_results.get((q,False),[[0.]*3]*2) for q in ids])
    br=np.array([all_results[q,False] for q in bs]); blind=np.array([all_results[q,True] for q in bs])
    draws=rng.integers(len(ids),size=(1000,len(ids)))
    for i,arm in enumerate(('locked90','unlocked','N1_chained')):
        a,b=real[:,:,i].T; delta=b-a
        lo,hi=np.quantile(delta[draws].mean(1),[.025,.975])
        print(f'M66_AS355|cohort={label}|arm={arm}|n={len(ids)}|h1n1={a.mean():.6f}|as355={b.mean():.6f}|rescues={(delta>0).sum()}|damages={(delta<0).sum()}|blind_n={len(bs)}|blind_mrr={blind[:,1,i].mean():.6f}|delta_spec={(br[:,1,i]-blind[:,1,i]).mean():.6f}|lo={lo:.6f}|hi={hi:.6f}',flush=True)
p=WORK/'as355_glacier_scores.parquet'
(WORK/'manifest.json').write_text(json.dumps(dict(file=p.name,sha256=sha(p),rows=len(rows),coverage='intersection of policy scores with fixed Fork 3 candidate inputs',donor_holdout_overlap=0),indent=2))
'''
run=run.replace('from rdkit.Chem import rdMolDescriptors\nWORK','WORK',1)
n['cells']=[cell(pre),cell(h+'\n'+helpers+'\n'+chain+'\n'+run)]
m=dict(id='krishnaanchal/casmi26-teammate-job4-as355-vs-h1n1-cv',title='casmi26-teammate-job4-as355-vs-h1n1-cv',code_file='notebook.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_internet=False,machine_shape='NvidiaTeslaT4',competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],dataset_sources=['metric/rdkit-2026-3-3-wheel','dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets'],kernel_sources=['krishnaanchal/fork-3-casmi26-teammate-job3a-oof-feature-produce'])
for folder in ('teammate_job4_as355','exec66_job4_preflight'):
    d=r/folder;d.mkdir(exist_ok=True)
    if folder.endswith('preflight'):
        n['cells']=n['cells'][:1]
        m.update(id='krishnaanchal/casmi26-job4-exec66-cpu-preflight',title='casmi26-job4-exec66-cpu-preflight',enable_gpu=False)
        m.pop('machine_shape')
    (d/'notebook.ipynb').write_text(json.dumps(n))
    (d/'kernel-metadata.json').write_text(json.dumps(m))
