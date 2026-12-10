import ast,base64,gzip,json
from pathlib import Path
root=Path('casmi26_gold')
prod=root/'sub_s2_0512_stage2_reranker'
diag=root/'exec67_s2_live_cpu'
p=prod/'notebook.ipynb'
nb=json.loads(p.read_text(encoding='utf8'))
s=''.join(nb['cells'][55]['source'])
for a in ast.walk(ast.parse(s)):
    if not isinstance(a,ast.Constant) or not isinstance(a.value,str) or len(a.value)<1000:continue
    try: h1=gzip.decompress(base64.b64decode(a.value)).decode()
    except Exception:continue
    if 'def launch_model(' in h1:break
else:raise ValueError('H1N1 source missing')
h1=h1.replace("    receipt.replace(WORK/'s2_direct_lib_sim.json')", """    receipt.replace(WORK/'s2_direct_lib_sim.json')
    skipped = sorted(set(evidence.molecule_id.astype(str)) - set(eligible.index.astype(str)))
    (WORK/'s2_unprocessed_queries.json').write_text(json.dumps(skipped))""")
h1=h1.replace("        raise RuntimeError('No positive same-formula groups with paired adduct coverage')", """        for kind in ('ice','gl'):
            (WORK/f'{kind}_out.json.raw.json').write_text('{}')
        print('[h1n1-pos] n_groups=0 paired_rows=0 n_changed=0',flush=True)
        return""")
h1=h1.replace("    test = found('test.parquet','enveda-CASMI26-molecule-id-mass-spectra')", """    test = (Path(os.environ['S2_CPU_QUERY_FILE']) if 'S2_CPU_QUERY_FILE' in os.environ
            else found('test.parquet','enveda-CASMI26-molecule-id-mass-spectra'))""")
compile(h1,'<h1n1>', 'exec')
s=s.replace(ast.get_source_segment(s,a),repr(base64.b64encode(gzip.compress(h1.encode(),mtime=0)).decode()),1)
nb['cells'][55]['source']=s.splitlines(keepends=True)
r=prod/'sub_s2_stage2.py'
runner=r.read_text()
runner=runner.replace("    direct = json.loads((work/'s2_direct_lib_sim.json').read_text())","""    direct = json.loads((work/'s2_direct_lib_sim.json').read_text())
    unprocessed = set(json.loads((work/'s2_unprocessed_queries.json').read_text()))
    if unprocessed & direct.keys():
        raise ValueError('S2 processed and placeholder query IDs overlap')""")
runner=runner.replace('        check_time()\n        try:\n            query_rows','        check_time()\n        if query_id in unprocessed:\n            continue\n        try:\n            query_rows',1)
r.write_text(runner,encoding='utf8')
runner='\n\n'.join((prod/name).read_text(encoding='utf-8-sig') for name in ('stage2_raw_collector.py','stage2_parent_consensus.py','sub_s2_stage2.py'))
s=''.join(nb['cells'][57]['source'])
a=ast.parse(s).body[0].value
s=s.replace(ast.get_source_segment(s,a),repr(runner),1)
nb['cells'][57]['source']=s.splitlines(keepends=True)
for i,c in enumerate(nb['cells']):
    if c['cell_type']=='code':compile(''.join(c['source']),f'<S2 cell {i}>','exec')
p.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf8')

p=diag/'notebook.ipynb'
nb=json.loads(p.read_text(encoding='utf8'))
s=''.join(nb['cells'][1]['source'])
for node in ast.parse(s).body:
    if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
        val={'H1':h1,'RUNNER':runner}.get(node.targets[0].id)
        if val is not None:
            seg=ast.get_source_segment(''.join(nb['cells'][1]['source']),node.value)
            s=s.replace(seg,repr(val),1)
point="direct=evidence[evidence.processed].groupby('molecule_id').library_max.max()"
audit=r"""
preview=direct.reindex(incoming.index)
if len(preview)!=400:
    raise ValueError(f'Expected 400 preview rows, got {len(preview)}')
processed=set(evidence.loc[evidence.processed,'molecule_id'])
missing_active=int(preview.loc[preview.index.isin(processed)].isna().sum())
placeholder=int((~preview.index.isin(processed)).sum())
bins={'missing':preview.isna(),'lt80':preview.lt(.80),'b80_90':preview.ge(.80)&preview.lt(.90),'ge90':preview.ge(.90)}
"""
s=s.replace(point,point+'\n'+audit,1)
a=s.index("positive=choose('[M+H]+', True)")
b=s.index("print('SUBS2_CPU_SCOPE",a)
new=r"""
positives=set(test_meta.loc[test_meta.adduct.eq('[M+H]+'),'molecule_id'].astype(str))
def repeated_groups(listing):
    from collections import Counter
    groups=Counter(filter(None,(formula(sm) for sm in listing.split(';')[:25])))
    return sum(n>=2 for n in groups.values())
positive_group_counts={name:sum(repeated_groups(incoming.loc[k,'smiles'])
    for k in preview.index[mask] if k in positives) for name,mask in bins.items()}
print('M70_GATE_AUDIT|'+'|'.join(f'{k}={int(v.sum())}' for k,v in bins.items())+
      f'|missing_processed={missing_active}|unprocessed={placeholder}|pos_iso_lt90={positive_group_counts["lt80"]+positive_group_counts["b80_90"]}'+
      '|'+ '|'.join(f'pos_iso_{k}={v}' for k,v in positive_group_counts.items()),flush=True)
if missing_active:
    raise ValueError(f'Active N1 gate IDs missing: {missing_active}')
train=_pf_file(comp,'train.parquet')
hold_file=_pf_file(_pf_mount('krishnaanchal','casmi-fpnet-v2-holdout','notebooks'),'val_split_v2.json')
import re
hold=set(re.findall(r'\b[A-Z]{14}\b',hold_file.read_text()))
if len(hold)<338:raise ValueError('Invalid CV holdout mask')
positive=choose('[M+H]+', True)
negative=choose('[M-H]-', False)
if positive and negative and positive[0]!=negative[0]:
    keys=[positive[0],negative[0]]
    queries=pd.read_parquet(test,filters=[('molecule_id','in',keys)])
    evidence=evidence[evidence.molecule_id.isin(keys)]
    source='test'
else:
    reference=_pf_file(_pf_mount('krishnaanchal','fork-3-casmi26-teammate-job3a-oof-feature-produce','notebooks'),'m47_candidates.parquet')
    # Use reference identities and recorded gate only to select the held-out inputs.
    columns=['query_id','smiles','base_rank','formula','fragment_sign','in_vt','direct_lib_sim']
    meta=pd.read_parquet(reference,columns=columns)
    meta=meta[meta.query_id.isin(hold)&meta.direct_lib_sim.lt(.90)]
    def pick(sign):
        choices=[]
        for key,g in meta[meta.fragment_sign.eq(sign)].groupby('query_id'):
            g=g.sort_values('base_rank',kind='stable')
            if len(g)<4:
                continue
            groups={}
            for sm in g.smiles:
                f=formula(sm)
                if f is not None:
                    groups.setdefault(f,[]).append(sm)
            pair=next((v[:2] for v in groups.values() if len(v)>=2),None)
            if sign==1 and pair is None:
                continue
            must=list(pair or [])
            vt=[sm for sm in g.loc[g.in_vt.eq(True),'smiles'] if sm not in must]
            must+=vt[:3]
            pool=list(dict.fromkeys(must+g.smiles.tolist()))[:8]
            choices.append((len(vt),key,pool,float(g.direct_lib_sim.iloc[0])))
        if not choices:
            raise ValueError(f'No eligible holdout query for polarity {sign}')
        _,key,pool,gate=max(choices,key=lambda row:(row[0],row[1]))
        return key,pool,gate
    pk,ps,pg=pick(1)
    nk,ns,ng=pick(-1)
    if pk==nk:raise ValueError('Expected two distinct holdout identities')
    positive,negative=(pk,ps),(nk,ns)
    keys=[pk,nk]
    queries=pd.read_parquet(train,filters=[('inchikey14','in',keys)])
    queries=queries[((queries.inchikey14==pk)&queries.adduct.eq('[M+H]+'))|
                    ((queries.inchikey14==nk)&queries.adduct.eq('[M-H]-'))].copy()
    queries['molecule_id']=queries.inchikey14.astype(str)
    if set(queries.molecule_id)!=set(keys):raise ValueError('Missing raw held-out spectra')
    evidence=pd.DataFrame(dict(molecule_id=keys,processed=[True,True],library_max=[pg,ng]))
    source='val_split_v2'
queries.to_parquet(work/'effective_query_spectra.parquet',index=False)
os.environ['S2_CPU_QUERY_FILE']=str(work/'effective_query_spectra.parquet')
evidence.to_parquet(work/'frozen_candidate_evidence.parquet',index=False)
pd.DataFrame([(k,';'.join(p)) for k,p in [positive,negative]],columns=['molecule_id','smiles']).to_csv(work/'submission.csv',index=False)
print(f'M70_QUERY_SOURCE|source={source}|queries=2|max_candidates=8',flush=True)
"""
s=s[:a]+new+s[b:]
s=s.replace("['rerank_tail'](work/'submission.csv',test,False)", "['rerank_tail'](work/'submission.csv',work/'effective_query_spectra.parquet',False)")
compile(s,'<CPU>', 'exec')
nb['cells'][1]['source']=s.splitlines(keepends=True)
p.write_text(json.dumps(nb),encoding='utf8')
p=diag/'kernel-metadata.json'
m=json.loads(p.read_text())
artifact='krishnaanchal/fork-3-casmi26-teammate-job3a-oof-feature-produce'
if artifact not in m['kernel_sources']:m['kernel_sources'].append(artifact)
p.write_text(json.dumps(m),encoding='utf8')
print('EXEC70_PRODUCTION_AND_CPU_SYNTAX_PASS')
