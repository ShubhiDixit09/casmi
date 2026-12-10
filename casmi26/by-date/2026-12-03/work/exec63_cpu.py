from pathlib import Path
import ast,json
r=Path('casmi26_gold')
d=r/'m63_stage2_parity';d.mkdir(exist_ok=True)
n=json.loads((r/'m62_stage2_live_parity/notebook.ipynb').read_text())
s=n['cells'][1]['source']
module=s[s.index('from functools import lru_cache'):s.index('\ndef cv(')]
module=module.replace("SOURCE = ['direct_lib_sim','in_main','in_vt','in_analog','multi_source_count',\n          'base_rank','inv_base_rank','vt_pid_cos','vt_pid_matches','np_likeness']","SOURCE = ['vt_pid_cos','vt_pid_matches']")
module=module.replace("('direct_lib_sim','vt_pid_cos','vt_pid_matches')","('vt_pid_cos','vt_pid_matches')")
module='\n'.join(l for l in module.splitlines() if 'out[\'inv_base_rank\']' not in l and 'out[\'multi_source_count\']' not in l)
module=module[:module.index('\ndef prepare(')]+module[module.index('\ndef transform('):]
compile(module,'<module>','exec')
(d/'stage2_live_features.py').write_text(module,encoding='utf8')
cv=s[s.index('\ndef cv('):s.index('\nd=f.sort_values')]
cv=cv.replace("        if np.intersect1d",'''        lmodel.booster_.save_model(str(bundle/f'lgb_f{fold_id}.txt'))
        cmodel.save_model(str(bundle/f'cat_f{fold_id}.cbm'))
        if np.intersect1d''')
cv=cv.replace('for tr,va in GroupKFold(5).split(x,groups=d.truth):','for fold_id,(tr,va) in enumerate(GroupKFold(5).split(x,groups=d.truth)):')
wheel=(r/'exec60_formula/notebook.ipynb')
z=json.loads(wheel.read_text())['cells'][1]['source']
wheel=z[z.index("wheel=one("):z.index('MAX_QUERIES=None')]
body=wheel+'''
import sys
from functools import lru_cache
from rdkit import Chem,rdBase
if rdBase.rdkitVersion!='2026.03.3':
    raise ValueError('Unexpected RDKit version')
work=Path('/kaggle/working')
module_path=work/'stage2_live_features.py'
module_path.write_text(MODULE,encoding='utf8')
sys.path.insert(0,str(work))
from stage2_live_features import ELEMENTS,FEATURES,transform
from collections import Counter
@lru_cache(maxsize=None)
def formula(sm):
    m=Chem.MolFromSmiles(sm)
    if m is None: return None
    counts=Counter(a.GetSymbol() for a in Chem.AddHs(m).GetAtoms())
    return tuple(counts[e] for e in ELEMENTS) if not counts.keys()-set(ELEMENTS) else None
d=f.sort_values(['query_id','base_rank'],kind='stable').reset_index(drop=True)
d['formula']=d.smiles.map(formula)
x,b=transform(d),transform(d,True)
max_diff=0.
for pre,actual in [('feature_',x),('blind_feature_',b)]:
    for k in FEATURES:
        a=actual[k].to_numpy(dtype=float)
        e=d[pre+k].to_numpy(dtype=float)
        finite=np.isfinite(a)&np.isfinite(e)
        mismatch=(np.isnan(a)!=np.isnan(e)) | (np.isposinf(a)!=np.isposinf(e)) | (np.isneginf(a)!=np.isneginf(e))
        diff=float(np.max(np.abs(a[finite]-e[finite]),initial=0))
        max_diff=max(max_diff,diff)
        if mismatch.any() or diff>=1e-5:
            print(f'M63_PARITY_FAIL|feature={pre+k}|nonfinite_mismatches={mismatch.sum()}|max_abs_diff={diff:.12g}',flush=True)
            raise ValueError('Fork 3 numerical feature parity failed')
print(f'M63_PARITY_PASS|max_abs_diff={max_diff:.12g}|nonfinite_mismatches=0|rows={len(d)}',flush=True)
bundle=work/'stage2_live_bundle'
bundle.mkdir(exist_ok=True)
'''+cv+'''
out=cv(d,x,b)
def rr(order,truth):
    return 1/(order.index(truth)+1) if truth in order[:25] else 0
scores={}
for q,g in out.groupby('query_id',sort=False):
    truth=g.truth.iloc[0]
    top=g.head(25).reset_index(drop=True)
    groups=[p.index.to_numpy() for _,p in top.groupby('formula',dropna=True) if p[['ice_cos','glacier_cos']].notna().all(axis=1).sum()>=2]
    stage=rr(g.sort_values('ens',ascending=False,kind='stable').key.tolist(),truth)
    scores[q]={'stage':stage,'eligible':bool(groups)}
    for lock in (.90,None):
        order=np.arange(len(top))
        for ids in groups:
            cols=['ice_cos','glacier_cos','blind_ice_cos','blind_glacier_cos']
            ids=ids[np.isfinite(top.loc[ids,cols]).all(axis=1).to_numpy()]
            if lock is not None and float(top.direct_lib_sim.iloc[0])>=lock:
                ids=ids[ids!=0]
            if len(ids)>=2:
                raw=top.loc[ids,cols[:2]].to_numpy()
                z=(raw-raw.mean(0))/np.maximum(raw.std(0),1e-8)
                order[ids]=ids[np.argsort(-(1/(1+ids)+z.mean(1)),kind='stable')]
        scores[q][str(lock)]=rr(top.key.iloc[order].tolist(),truth)
rng=np.random.default_rng(63)
for name,keys in [('ALL_338',set(COHORT_KEYS)),('NP_238',set(NP_KEYS)),('NON_NP_100',set(COHORT_KEYS)-set(NP_KEYS)),('ELIGIBLE_ALL',{q for q,v in scores.items() if v['eligible']}),('ELIGIBLE_NP',{q for q,v in scores.items() if v['eligible'] and q in NP_KEYS})]:
    if name in ('ELIGIBLE_ALL','ELIGIBLE_NP') and len(keys)!={'ELIGIBLE_ALL':321,'ELIGIBLE_NP':231}[name]:
        raise ValueError(f'Historical H1N1 eligible denominator mismatch {name}: {len(keys)}')
    keys=sorted(keys)
    for lock in (.90,None):
        a=np.array([scores.get(q,{}).get(str(lock),0.) for q in keys])
        b0=np.array([scores.get(q,{}).get('stage',0.) for q in keys])
        delta=b0-a
        ix=rng.integers(len(keys),size=(1000,len(keys)))
        lo,hi=np.quantile(delta[ix].mean(1),[.025,.975])
        print(f'M63_H2H|cohort={name}|n={len(keys)}|lock={lock}|h1n1={a.mean():.6f}|stage2={b0.mean():.6f}|delta={delta.mean():.6f}|lo={lo:.6f}|hi={hi:.6f}',flush=True)
(bundle/'stage2_live_features.py').write_text(MODULE)
contract=dict(features=FEATURES,parity_max_abs_diff=max_diff,inputs='raw per-candidate model scores and representative spectrum',normalization='population std with 1e-6 floor',scope='Fork 3 numerical parity; live score generation requires separate smoke')
(bundle/'live_feature_contract.json').write_text(json.dumps(contract,indent=2))
files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(bundle.iterdir())}
(bundle/'manifest.json').write_text(json.dumps(files,indent=2))
print('M63_BUNDLE|manifest_sha256='+hashlib.sha256((bundle/'manifest.json').read_bytes()).hexdigest(),flush=True)
'''
n['cells'][1]['source']='MODULE='+repr(module)+'\n'+body
for c in n['cells']:compile(c['source'],'<m63>','exec')
(d/'notebook.ipynb').write_text(json.dumps(n))
m=json.loads((r/'m62_stage2_live_parity/kernel-metadata.json').read_text())
m.update(id='krishnaanchal/casmi26-m63-stage2-parity-export-cpu',title='casmi26-m63-stage2-parity-export-cpu')
(d/'kernel-metadata.json').write_text(json.dumps(m))
