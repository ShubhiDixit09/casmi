import ast,json,re
from pathlib import Path
r=Path('casmi26_gold')
d=r/'exec67_s2_live_cpu';d.mkdir(exist_ok=True)
n=json.loads(next(Path('work/exec67-fork3').glob('*.ipynb')).read_text(encoding='utf-8-sig'))
s2=r/'sub_s2_0512_stage2_reranker'
raw=(s2/'stage2_raw_collector.py').read_text(encoding='utf-8-sig')
pre=''.join(n['cells'][0]['source'])
pre+='''
bundle=one('live_feature_contract.json','casmi26-m63-stage2-parity-export-cpu').parent
receipt=bundle/'manifest.json'
with receipt.open('rb') as stream:
    if hashlib.file_digest(stream,'sha256').hexdigest()!='765b1634226e5a20090fdcdd46dc98a3bf1a8a2e4e92feefb0b0650b4ea4448c':
        raise ValueError('Stage-2 manifest SHA mismatch')
files=json.loads(receipt.read_text())
if len(files)!=12:
    raise ValueError('Expected twelve Stage-2 bundle files')
for name,expected in files.items():
    pin(bundle/name,expected)
reference=one('m47_candidates.parquet','fork-3-casmi26-teammate-job3a-oof-feature-produce')
print('SUBS2_PREFLIGHT_PASS bundle_sha256=12/12',flush=True)
'''
s=''.join(n['cells'][1]['source'])
s=re.sub(r'(?m)^MAX_QUERIES=.*$', 'MAX_QUERIES=2',s)
s=re.sub(r'(?m)^MAX_CANDS_SMOKE=.*$', 'MAX_CANDS_SMOKE=10',s)
s=s.replace('time.monotonic()+4.2*3600','time.monotonic()+350')
s=s.replace('    for panel,part in [(\'ALL_UNSEEN\',data),(\'NP_VT15\',data[data.is_np_vt15])]:\n        if not part.empty and part[\'ice_cos\'].notna().any():\n            h1n1_sweep(part.assign(cohort=\'unseen_val_split_v2\'),panel=panel)\n','')
s=s.replace('    x,xb=transform(data),transform(data,blind=True)','    real_producer_check(data,bundle,reference)\n    x,xb=transform(data),transform(data,blind=True)')
hook=r'''
def real_producer_check(data,bundle,reference):
    import importlib.util
    import lightgbm as lgb
    from catboost import CatBoostRanker
    spec=importlib.util.spec_from_file_location('shared_live_features',bundle/'stage2_live_features.py')
    shared=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shared)
    models=[(lgb.Booster(model_file=str(bundle/f'lgb_f{i}.txt')),CatBoostRanker().load_model(str(bundle/f'cat_f{i}.cbm'))) for i in range(5)]
    keys=['query_id','smiles']
    channels={'neural':['base_neural','v3'],'ice':['ice_cos','ice_match'],
              'glacier':['glacier_cos','glacier_match'],'fiora':['fiora_cos','fiora_match'],
              'parent':['vt_pid_cos','vt_pid_matches']}
    inputs={k:data[keys+v].copy() for k,v in channels.items()}
    names={c for cs in channels.values() for c in cs}
    base=assemble_live_raw(data.drop(columns=list(names)),inputs)
    features=shared.transform(base)
    orig=transform(data)[shared.FEATURES]
    def parity(a,b,label):
        a,b=np.asarray(a,float),np.asarray(b,float)
        if not np.array_equal(np.isnan(a),np.isnan(b)) or not np.array_equal(np.isinf(a),np.isinf(b)):
            raise ValueError(f'Parity nonfinite mismatch {label}')
        mask=np.isfinite(a)&np.isfinite(b)
        diff=float(np.max(np.abs(a[mask]-b[mask]),initial=0))
        if diff>=1e-5:raise ValueError(f'Parity error {label}: {diff:.12g}')
        return diff
    diff=parity(features,orig,'bounded derived transform')
    check=['vt_pid_cos','vt_pid_matches','abs_ppm','fragment_explained','loss_feasible']
    score=base[keys].join(features[check])
    cols=['feature_'+k for k in check]
    ref=pd.read_parquet(reference,columns=keys+cols)
    joined=score.merge(ref,on=keys,how='inner',validate='one_to_one')
    if joined.query_id.nunique()!=2 or not joined.feature_vt_pid_cos.gt(0).any():
        raise ValueError(f'Fork 3 deterministic comparison coverage insufficient: {len(joined)}')
    diff=max(diff,parity(joined[check],joined[cols],'Fork 3 deterministic reference'))
    cover={k:int(features[k].fillna(0).gt(0).sum()) for k in ['ice_match','glacier_match','fiora_match','vt_pid_cos','fragment_explained','loss_feasible']}
    cover.update({k:int(features[k].notna().sum()) for k in ['base_neural_raw','v3_raw']})
    if not all(cover.values()):
        raise ValueError(f'Nonzero real-producer coverage missing {cover}')
    for k,g in base.groupby('query_id',sort=False):
        old=g.smiles.tolist()
        assembled=collect(g,k,old)
        order=predict_order(assembled,shared.transform,models,protect_high=False)
        if set(order)!=set(old):raise ValueError(f'Membership changed for {k}')
        locked=predict_order(assembled.assign(direct_lib_sim=.90),shared.transform,models)
        if locked!=old:raise ValueError('0.90 regime failed')
    print('SUBS2_RAW_PRODUCER_COVERAGE|'+ '|'.join(f'{k}={v}' for k,v in cover.items()),flush=True)
    print(f'SUBS2_FORK3_RAW_PRODUCERS_PASS|queries=2|reference_rows={len(joined)}|max_abs_diff={diff:.12g}|finite_predictions=True|models=10|rank1_locked_ge90=True|exceptions=0',flush=True)
'''
i=s.rfind('\nif not PREFLIGHT_ONLY:')
if i<0:raise ValueError('Producer entry point not found')
s=s[:i]+'\n'+raw+'\n'+hook+s[i:]
for c,t in zip(n['cells'],[pre,s]):
    compile(t,'<live CPU>', 'exec')
    c['source']=t
(d/'notebook.ipynb').write_text(json.dumps(n),encoding='utf8')
m=json.loads(Path('work/exec67-fork3/kernel-metadata.json').read_text())
slug='casmi26-sub-s2-exec67-cpu-live-e2e'
m.update(id='krishnaanchal/'+slug,title=slug,code_file='notebook.ipynb',enable_gpu=False)
m.pop('machine_shape',None);m.pop('id_no',None)
m['kernel_sources']+=['krishnaanchal/fork-3-casmi26-teammate-job3a-oof-feature-produce','krishnaanchal/casmi26-m63-stage2-parity-export-cpu']
(d/'kernel-metadata.json').write_text(json.dumps(m))
print('Fork 3 real raw-producer CPU notebook syntax PASS')
