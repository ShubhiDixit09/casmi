from pathlib import Path
import json,re,hashlib
r=Path('casmi26_gold')
d=r/'sub_s2_0512_stage2_reranker';d.mkdir(exist_ok=True)
n=json.loads((r/'sub_n1_0512_clean_stack/notebook.ipynb').read_text())
m=json.loads((r/'sub_n1_0512_clean_stack/kernel-metadata.json').read_text())
pref=json.loads((r/'exec64_s2_preflight/notebook.ipynb').read_text())['cells'][0]['source']
# Keep the verified N1 preflight and use the identical S2 pin checks.
n['cells'][0]['source']=pref
worker='''
def s2_live_apply():
    import importlib.util
    import lightgbm as lgb
    from catboost import CatBoostRanker
    work=Path('/kaggle/working')
    raw=work/'s2_live_candidate_scores.parquet'
    if not raw.is_file():
        raise FileNotFoundError('S2 raw score collector has not materialized s2_live_candidate_scores.parquet')
    spec=importlib.util.spec_from_file_location('stage2_live_features',bundle/'stage2_live_features.py')
    features=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(features)
    contract=json.loads((bundle/'live_feature_contract.json').read_text())
    if list(features.FEATURES)!=contract['features']:
        raise ValueError('Stage-2 ordered feature contract differs')
    models=[(lgb.Booster(model_file=str(bundle/f'lgb_f{i}.txt')),CatBoostRanker().load_model(str(bundle/f'cat_f{i}.cbm'))) for i in range(5)]
    incoming=pd.read_csv(work/'submission.csv',dtype=str,keep_default_na=False)
    frame=pd.read_parquet(raw)
    groups={str(q):g for q,g in frame.groupby('query_id',sort=False)}
    revised=[]
    for q,value in incoming[['molecule_id','smiles']].itertuples(index=False,name=None):
        pool=value.split(';')
        g=groups.get(q)
        if g is None or g.smiles.duplicated().any() or set(g.smiles)!=set(pool):
            raise ValueError(f'S2 raw candidate coverage mismatch: {q}')
        h=g.set_index('smiles').loc[pool].reset_index()
        x=features.transform(h)
        votes=[]
        for a,b in models:
            for model in (a,b):
                z=model.predict(x)
                if not np.isfinite(z).all():
                    raise ValueError(f'Nonfinite S2 prediction for {q}')
                votes.append(pd.Series(z).rank(pct=True).to_numpy())
        z=np.mean(votes,axis=0)
        if float(h.direct_lib_sim.iloc[0])>=.90:
            z[0]=np.inf
        revised.append(';'.join(pool[i] for i in np.argsort(-z,kind='stable')))
    temp=work/'s2_submission.tmp'
    incoming.assign(smiles=revised).to_csv(temp,index=False)
    os.replace(temp,work/'submission.csv')

try:
    s2_live_apply()
except Exception as error:
    if not _vt_rerun:
        raise
    print(f'[s2] keeping N1 rankings: {error}',flush=True)
'''
i=next(i for i,c in enumerate(n['cells']) if 'if not _vt_rerun:\n    _smoke_submission' in ''.join(c['source']))
n['cells'].insert(i,dict(cell_type='code',source=worker,metadata={},outputs=[],execution_count=None))
blob=re.search(r"FROZEN_B64 = '([^']+)'",pref)[1]
if hashlib.sha256(blob.encode()).hexdigest()!='2a0cb5f621e46dd060d3035f8468166cdb4212d104abbf83d0dc7610511e83c3':raise ValueError('Frozen SHA mismatch')
for c in n['cells']:
    if c['cell_type']=='code':compile(''.join(c['source']),'<s2>','exec')
m.update(id='krishnaanchal/casmi26-sub-s2-0512-stage2-reranker',title='casmi26-sub-s2-0512-stage2-reranker')
m['kernel_sources'].append('krishnaanchal/casmi26-m63-stage2-parity-export-cpu')
(d/'kernel-metadata.json').write_text(json.dumps(m,indent=2))
(d/'notebook.ipynb').write_text(json.dumps(n))
(d/'INPUTS.md').write_text('Local S2 draft. The consumer requires s2_live_candidate_scores.parquet for all final N1 candidates. The upstream shared raw-score collector is not implemented. The smoke fails loudly if the table or candidate coverage is absent. Hidden reruns retain N1 CSV on error.\n')
print('S2 draft syntax/frozen pin PASS',len(m['dataset_sources']),len(m['kernel_sources']))
