import ast,json,copy
from pathlib import Path
root=Path('casmi26_gold')
base=json.loads((root/'m54_formula_clean_v4/notebook.ipynb').read_text(encoding='utf-8-sig'))
src=base['cells'][1]['source']; nodes=ast.parse(src).body
names={'COHORT_KEYS','NP_KEYS','HOLDOUT'}
constants='\n'.join(ast.get_source_segment(src,x) for x in nodes if isinstance(x,ast.Assign) and isinstance(x.targets[0],ast.Name) and x.targets[0].id in names)
pre='''
from pathlib import Path
import hashlib, json, time, subprocess, sys
import numpy as np
import pandas as pd
t0=time.monotonic()
root=Path('/kaggle/input')
def one(name,slug):
    hits=[x for x in root.rglob(name) if slug in x.parts]
    if len(hits)!=1: raise ValueError(f'{name}: expected one {slug} mount, found {hits}')
    return hits[0]
path=one('m47_candidates.parquet','fork-3-casmi26-teammate-job3a-oof-feature-produce')
manifest=json.loads(path.with_name('m47_manifest.json').read_text())
if manifest['query_denominator']!=338 or manifest['grouping']!='tautomer-canonical InChIKey14':
    raise ValueError('Unexpected Fork 3 manifest')
f=pd.read_parquet(path)
if len(f)!=manifest['rows'] or not f.upstream_oof.eq(True).all():
    raise ValueError('Fork 3 row count or OOF indicator mismatch')
paired=set(f.loc[f.blind_base_neural.notna() & f.blind_mz.map(len).gt(0),'query_id'])
empty={'GOQYKNQRPGWPLP','OILAIQUEIWYQPH'}
if set(COHORT_KEYS)-set(f.query_id)!=empty or set(f.query_id)-set(COHORT_KEYS) or set(f.loc[f.is_np_vt15,'query_id'])!=set(NP_KEYS) or len(paired)!=285:
    raise ValueError('Fixed cohort or paired control mismatch')
print(f'M60_PREFLIGHT|rows={len(f)}|queries={f.query_id.nunique()}|blind={len(paired)}|secs={time.monotonic()-t0:.2f}',flush=True)
'''
common='''
def report(arms,prefix,comparator=None):
    rng=np.random.default_rng(60)
    for cohort,keys in [('ALL_UNSEEN',COHORT_KEYS),('NP_VT15',NP_KEYS)]:
        ids=sorted(keys)
        blind_ids=[q for q in ids if q in paired]
        for name,results in arms.items():
            a,b=np.array([results.get(q,(0,0,0,0,0))[:2] for q in ids]).T
            real,blind=np.array([results[q][1:3] for q in blind_ids]).T
            d=b-a
            boot=rng.integers(len(ids),size=(1000,len(ids)))
            lo,hi=np.quantile(d[boot].mean(1),[.025,.975])
            extra=''
            if comparator is not None:
                delta=b-np.array([comparator.get(q,0.) for q in ids])
                x,y=np.quantile(delta[boot].mean(1),[.025,.975])
                extra=f'|linear_lo={x:.6f}|linear_hi={y:.6f}'
            t=np.mean([results.get(q,(0,0,0,0,0))[3] for q in ids])
            print(f'{prefix}|cohort={cohort}|arm={name}|n={len(ids)}|base_mrr25={a.mean():.6f}|mrr25={b.mean():.6f}|blind_n={len(blind_ids)}|blind_mrr25={blind.mean():.6f}|delta_spec={(real-blind).mean():.6f}|rescues={(d>0).sum()}|damages={(d<0).sum()}|boot95_lo={lo:.6f}|boot95_hi={hi:.6f}|ranks2_5_delta={t:.6f}{extra}',flush=True)
def rr(order,truth):
    return 1/(order.index(truth)+1) if truth in order[:25] else 0.
'''
wheel='''
wheel=one('rdkit-2026.3.3-cp313-cp313-manylinux_2_28_x86_64.whl','rdkit-2026-3-3-wheel')
if hashlib.sha256(wheel.read_bytes()).hexdigest()!='9a21f96d92c434c32a4c0d1cc6ebde5f0e57ddbbf24cbfbfd085a3a80e1ceab3': raise ValueError('RDKit wheel checksum mismatch')
subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','-q',str(wheel)],check=True,timeout=90)
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
'''
def save(folder,slug,body,rdkit=False):
    d=root/folder;d.mkdir(exist_ok=True)
    nb=copy.deepcopy(base)
    nb['cells']=[]
    for s in (constants+'\n'+pre,common+body):
        compile(s,'<exec60>','exec')
        nb['cells'].append(dict(cell_type='code',source=s,metadata={},execution_count=None,outputs=[]))
    (d/'notebook.ipynb').write_text(json.dumps(nb),encoding='utf8')
    meta=dict(id='krishnaanchal/'+slug,title=slug,code_file='notebook.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_internet=False,competition_sources=[],kernel_sources=['krishnaanchal/fork-3-casmi26-teammate-job3a-oof-feature-produce'],dataset_sources=['metric/rdkit-2026-3-3-wheel'] if rdkit else [])
    (d/'kernel-metadata.json').write_text(json.dumps(meta),encoding='utf8')
helpers='\n'.join(src.splitlines()[:next(x.lineno for x in nodes if isinstance(x,ast.FunctionDef) and x.name=='formula_cv')-1])
save('exec60_formula','casmi26-m53-formula-consensus-clean-v4',wheel+'\n'+helpers+'''
arms={k:{} for k in ('nlc','mass_formula_only','nlc_then_mass_formula_only')}
for q,g in f.groupby('query_id'):
    results={}
    for blind in (False,True):
        if blind and q not in paired: continue
        h=g.sort_values('blind_base_neural',ascending=False,kind='stable') if blind else g.sort_values('base_rank',kind='stable')
        h=h.head(25)
        s=h.iloc[0]; keys=h.key.tolist(); smiles=h.smiles.tolist()
        mass=float(s.blind_donor_mass if blind else s.neutral_mass)
        prefix='blind_' if blind else ''
        direct=float(s[prefix+'direct_lib_sim'])
        prec=mass+(1.007276 if s.fragment_sign>0 else -1.007276) if blind else float(s.precursor_mz)
        spec=pd.DataFrame([dict(adduct='[M+H]+' if s.fragment_sign>0 else '[M-H]-',precursor_mz=prec,ms2_mzs=s[prefix+'mz'],ms2_normalized_intensities=s[prefix+'intensity'])])
        nlc=list(range(len(keys)))
        if direct<.90:
            scores,strength=nlc_scores(_nlc_spectra(spec),smiles)
            if scores is not None:
                ordered,_=nlc_rerank(smiles,scores,strength,protect=True)
                nlc=[smiles.index(x) for x in ordered]
        fs=[rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(x)) for x in smiles]
        clean=evidence_order(fs,mass)
        combo=[nlc[i] for i in evidence_order([fs[i] for i in nlc],mass)]
        results[blind]=[rr(keys,s.truth)]+[rr([keys[i] for i in order],s.truth) for order in (nlc,clean,combo)]
    for i,arm in enumerate(arms,1):
        arms[arm][q]=(*[results[False][j] for j in [0,i]],results.get(True,[0]*4)[i],0,0)
report(arms,'M57_FORM_CLEAN')
''',True)
stage=(root/'scripts/m47_stage2.py').read_text().replace("NEURAL = ('v80','v3')","NEURAL = ('base_neural','v3')")
stage=stage[:stage.index('\ndef report(')].replace('verbosity=-1)','verbosity=-1,n_jobs=4)').replace('allow_writing_files=False)','allow_writing_files=False,thread_count=4)')
stage=stage.replace("    result=d.copy()", "    if not np.isfinite(p).all(): raise ValueError('Nonfinite OOF predictions')\n    result=d.copy()")
stage=stage.replace('    result=d.copy()',"""        if va is None:
            raise ValueError('Missing validation fold')
    result=d.copy()""") if False else stage
stage=stage.replace("        for offset, matrix", "        if np.intersect1d(d.truth.iloc[tr],d.truth.iloc[va]).size: raise ValueError('Fold truth overlap')\n        print('M47_STAGE2|FOLD_DONE',flush=True)\n        for offset, matrix")
stage=stage.replace("    p = np.full", "    importance=np.zeros(x.shape[1])\n    p = np.full").replace("        for offset, matrix","        importance += lmodel.feature_importances_ / max(1,lmodel.feature_importances_.sum())\n        ci=cmodel.get_feature_importance(Pool(x.iloc[tr],y,group_id=d.query_id.iloc[tr].astype(str)))\n        importance += ci / max(1,ci.sum())\n        for offset, matrix").replace("    return result","    print('M47_STAGE2|IMPORTANCE|'+','.join(f'{x.columns[i]}:{importance[i]/10:.6f}' for i in np.argsort(-importance)[:10]),flush=True)\n    return result")
save('exec60_stage2','casmi26-stage2-job3b-reranker-cv',stage+'''
d=f.sort_values(['query_id','base_rank'],kind='stable').reset_index(drop=True)
x=d[['feature_'+k for k in FEATURES]].copy(); x.columns=FEATURES
b=d[['blind_feature_'+k for k in FEATURES]].copy(); b.columns=FEATURES
x=x.replace([np.inf,-np.inf],np.nan).astype(float)
b=b.replace([np.inf,-np.inf],np.nan).astype(float)
report_metrics=globals().get('report')
out=cv(d,x,b)
arms={k:{} for k in ('lgb','cat','ens')}
linear={}
for q,g in out.groupby('query_id'):
    truth=g.truth.iloc[0]
    baseline=rr(g.key.tolist(),truth)
    z=g.feature_base_neural_z.fillna(0)+g.feature_v3_z.fillna(0)
    linear[q]=rr(g.assign(linear=z).sort_values('linear',ascending=False,kind='stable').key.tolist(),truth)
    for arm in arms:
        real=rr(g.sort_values(arm,ascending=False,kind='stable').key.tolist(),truth)
        blind=rr(g.sort_values('blind' if arm=='ens' else 'blind_'+arm,ascending=False,kind='stable').key.tolist(),truth)
        arms[arm][q]=(baseline,real,blind,0,0)
report_metrics(arms,'M47_STAGE2',linear)
''',True)
tail=(root/'m57_facs_vs_sdr_cpu_cv/benchmark.py').read_text(encoding='utf-8-sig').split('def assess(')[0]
save('exec60_tail','casmi26-m57-facs-vs-sdr-cpu-cv','\n'+tail+'''
arms={'SDR':{}}
print('M60_TAIL|FACS_PENDING|missing=independent_library_similarity_and_forward_pair_trace',flush=True)
for q,g in f.groupby('query_id'):
    results=[]
    for blind in (False,True):
        if blind and q not in paired: continue
        h=g.sort_values('blind_base_neural',ascending=False,kind='stable') if blind else g.sort_values('base_rank',kind='stable')
        old=h.key.tolist(); truth=h.truth.iloc[0]
        prefix='blind_' if blind else ''
        scores=dict(zip(h.key,zip(h[prefix+'base_neural'],h[prefix+'v3'])))
        new=order_tail(old,scores,'SDR',0.,0.,set(),{})
        if new[:1]!=old[:1] or set(new)!=set(old):
            raise ValueError(f'SDR invariant failed for {q}')
        at=lambda xs: truth in xs[1:5]
        results.append((rr(old,truth),rr(new,truth),int(at(new))-int(at(old))))
    a,b,t=results[0]
    arms['SDR'][q]=(a,b,results[1][1] if len(results)>1 else 0,t,0)
report(arms,'M57_TAIL')
''')
analog_nb=json.loads((root/'m54_cc0_analog_15f_cpu/notebook.ipynb').read_text())
analog_src=analog_nb['cells'][1]['source']
analog_nodes=ast.parse(analog_src).body
reuse='\n'.join(ast.get_source_segment(analog_src,x) for x in analog_nodes if isinstance(x,ast.FunctionDef) and x.name=='install_analog_sources')
analog=(root/'scripts/m54_analog15.py').read_text(encoding='utf-8-sig')
analog=analog.replace('return direct, {}','return direct, {}, {}').replace('return direct, dict(zip(candidates.ik14,pred))','return direct, dict(zip(candidates.ik14,pred)), dict(zip(candidates.ik14,candidates.smiles))')
analog=analog.replace('    evaluations = {}','    evaluations = {}\n    exported = []')
analog=analog.replace('direct, pred = predict(real)','direct, pred, structures = predict(real)\n        exported.extend(dict(query_id=k,key=j,smiles=structures[j],score=v,blind=False) for j,v in pred.items())')
analog=analog.replace('bdirect, bpred = predict(blind) if blind else (0.,{})','bdirect, bpred, structures = predict(blind) if blind else (0.,{},{})\n        exported.extend(dict(query_id=k,key=j,smiles=structures[j],score=v,blind=True) for j,v in bpred.items())')
analog=analog.replace('    elapsed = time.monotonic()-start','    pd.DataFrame(exported,columns=["query_id","key","smiles","score","blind"]).to_parquet(WORK/"analog15_eval_preds.parquet",index=False)\n    elapsed = time.monotonic()-start')
analog=analog.replace('for p in (oof_path,full_path,WORK/', 'for p in (oof_path,full_path,WORK/"analog15_eval_preds.parquet",WORK/')
save('exec60_analog','casmi26-m54-cc0-analog-15f-cpu',wheel+'\n'+reuse+'\n'+analog+'''
from rdkit.Chem.MolStandardize import rdMolStandardize
WORK=Path('/kaggle/working')
TRAIN=one('train.parquet','enveda-CASMI26-molecule-id-mass-spectra')
taut=rdMolStandardize.TautomerEnumerator()
@lru_cache(maxsize=120000)
def identity(s):
    m=Chem.MolFromSmiles(s)
    return (Chem.MolToInchiKey(taut.Canonicalize(m))[:14],) if m is not None else (None,)
h=pd.read_parquet(TRAIN,columns=['normalized_smiles'],filters=[('inchikey14','in',HOLDOUT)])
hold=set(HOLDOUT)|{identity(s)[0] for s in h.normalized_smiles.dropna().unique()}
spectra={}
for q,g in f.groupby('query_id'):
    s=g.iloc[0]; sign=1 if s.fragment_sign>0 else -1
    ad='[M+H]+' if sign>0 else '[M-H]-'
    real=dict(adduct=ad,prec=float(s.precursor_mz),mz=s.mz,it=s.intensity)
    blind=[dict(adduct=ad,prec=float(s.blind_donor_mass)+sign*1.007276,mz=s.blind_mz,it=s.blind_intensity)] if q in paired else []
    spectra[q]=([real],blind)
install_analog_sources()
analog_cv(f.to_dict('records'),set(COHORT_KEYS),identity,spectra,hold)
''',True)
p=root/'exec60_analog/kernel-metadata.json'
m=json.loads(p.read_text());m['competition_sources']=['enveda-CASMI26-molecule-id-mass-spectra'];p.write_text(json.dumps(m))
