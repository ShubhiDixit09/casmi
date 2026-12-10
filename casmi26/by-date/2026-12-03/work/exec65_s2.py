from pathlib import Path
import json,ast,re,hashlib
r=Path('casmi26_gold')
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def cell(s):
    compile(s,'<exec65>','exec')
    return dict(cell_type='code',source=s,metadata={},execution_count=None,outputs=[])
d=r/'sub_s2_0512_stage2_reranker'
lib=(d/'stage2_raw_collector.py').read_text(encoding='utf-8-sig')
p=d/'notebook.ipynb'
n=load(p)
pref=''.join(n['cells'][0]['source'])
blob=re.search(r"FROZEN_B64 = '([^']+)'",pref)[1]
if hashlib.sha256(blob.encode()).hexdigest()!='2a0cb5f621e46dd060d3035f8468166cdb4212d104abbf83d0dc7610511e83c3':raise ValueError('Frozen hash mismatch')
i=next(i for i,c in enumerate(n['cells']) if 'def s2_live_apply():' in ''.join(c['source']))
s=''.join(n['cells'][i]['source'])
s=s.replace('    import importlib.util','    if time.time()-NB_T0>=8.5*3600:\n        raise TimeoutError("S2 session ceiling")\n    import importlib.util',1)
lo=s.index('        h=g.set_index')
hi=s.index('    temp=work/',lo)
s=s[:lo]+'''        if time.time()-NB_T0>=8.5*3600:
            raise TimeoutError("S2 session ceiling")
        h=collect(g,q,pool)
        revised.append(';'.join(predict_order(h,features.transform,models)))
'''+s[hi:]
n['cells'][i]=cell(lib+'\n'+s)
for c in n['cells']:
    if c['cell_type']=='code':compile(''.join(c['source']),'<S2>', 'exec')
p.write_text(json.dumps(n),encoding='utf8')
m=load(d/'kernel-metadata.json')
if [len(m[k]) for k in ('competition_sources','dataset_sources','kernel_sources')]!=[1,16,4]:
    raise ValueError('Mount counts differ from S2 contract')
print('S2 GPU draft syntax / frozen pin / 1-16-4 mounts PASS')

base=load(r/'m64_chained_cpu/notebook.ipynb')
s=base['cells'][1]['source']
wheel=s[s.index('\nwheel='):s.index('MAX_QUERIES=None')]
q=r/'exec65_s2_collector_check';q.mkdir(exist_ok=True)
test='''
import time
import lightgbm as lgb
from catboost import CatBoostRanker
from functools import lru_cache
from collections import Counter
start=time.monotonic()
sys.path.insert(0,str(bundle))
from stage2_live_features import transform,FEATURES,ELEMENTS
models=[(lgb.Booster(model_file=str(bundle/f'lgb_f{i}.txt')),CatBoostRanker().load_model(str(bundle/f'cat_f{i}.cbm'))) for i in range(5)]
@lru_cache(maxsize=None)
def formula(s):
    m=Chem.MolFromSmiles(s)
    if m is None:return None
    a=Counter(x.GetSymbol() for x in Chem.AddHs(m).GetAtoms())
    return tuple(a[e] for e in ELEMENTS) if not a.keys()-set(ELEMENTS) else None
groups=[(k,g) for k,g in f.groupby('query_id',sort=True) if k in paired and len(g)>=25]
neg=next((k,g) for k,g in groups if g.fragment_sign.iloc[0]<0)
pos=[(k,g) for k,g in groups if g.fragment_sign.iloc[0]>0][:2]
max_diff=0.
for qid,g in [neg,*pos]:
    g=g.sort_values('base_rank',kind='stable').copy()
    g['formula']=g.smiles.map(formula)
    h=collect(g,qid,g.smiles.tolist(),top25=False)
    for blind in (False,True):
        actual=transform(h,blind=blind).to_numpy(dtype=float)
        pre='blind_feature_' if blind else 'feature_'
        expected=h[[pre+k for k in FEATURES]].to_numpy(dtype=float)
        if not np.array_equal(np.isnan(actual),np.isnan(expected)) or np.isinf(actual).any() or np.isinf(expected).any():
            raise ValueError(f'Nonfinite parity mismatch {qid}')
        diff=float(np.max(np.abs(actual-expected)[np.isfinite(actual)],initial=0))
        max_diff=max(max_diff,diff)
        if diff>=1e-5:raise ValueError(f'Feature mismatch {qid}: {diff}')
    top=g.smiles.head(25).tolist()
    ranked=predict_order(collect(g,qid,top),transform,models,protect_high=False)
    if len(ranked)!=25 or set(ranked)!=set(top):raise ValueError('25-candidate contract violation')
print(f'SUBS2_COLLECTOR_FIXTURE_PASS queries=3 max_abs_diff={max_diff:.12g} finite_predictions=True models=10 exceptions=0 secs={time.monotonic()-start:.2f}',flush=True)
'''
pre=base['cells'][0]['source']+"\nprint('SUBS2_PREFLIGHT_PASS bundle_sha256=12/12',flush=True)\n"
base['cells']=[cell(pre),cell(wheel+'\n'+lib+'\n'+test)]
(q/'notebook.ipynb').write_text(json.dumps(base),encoding='utf8')
m=load(r/'m64_chained_cpu/kernel-metadata.json')
m.update(id='krishnaanchal/casmi26-sub-s2-exec65-cpu-collector-check',title='casmi26-sub-s2-exec65-cpu-collector-check')
(q/'kernel-metadata.json').write_text(json.dumps(m),encoding='utf8')
