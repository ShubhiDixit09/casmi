import ast,json,re,hashlib,copy
from pathlib import Path
r=Path('casmi26_gold')
def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,o):p.write_text(json.dumps(o),encoding='utf8')
def cell(s):return dict(cell_type='code',source=s,metadata={},outputs=[],execution_count=None)
d=r/'m62_stage2_live_parity';d.mkdir(exist_ok=True)
n=load(r/'m61_stage2_stress/notebook.ipynb')
s=n['cells'][1]['source']
s=s[:s.index('variants={')]+'''
dropped=['direct_lib_sim','in_main','in_vt','in_analog','multi_source_count','base_rank']
print('M62_S2_LIVE|DROPPED_FROM_NO_NP|'+','.join(dropped),flush=True)
fields=[k for k in FEATURES if k not in dropped+['np_likeness','inv_base_rank']]
out=cv(d,x[fields],b[fields])
arms={'no_baserank_proxy':{}}
for q,g in out.groupby('query_id'):
    truth=g.truth.iloc[0]
    rank=lambda col:rr(g.sort_values(col,ascending=False,kind='stable').key.tolist(),truth)
    arms['no_baserank_proxy'][q]=(rr(g.key.tolist(),truth),rank('ens'),rank('blind'),0,0)
report(arms,'M62_S2_LIVE')
print('M62_S2_LIVE|EXPORT_HOLD|live_feature_producer_unverified',flush=True)
'''
n['cells'][1]['source']=s
save(d/'notebook.ipynb',n)
m=load(r/'m61_stage2_stress/kernel-metadata.json');m.update(id='krishnaanchal/casmi26-m62-stage2-live-parity-cpu',title='casmi26-m62-stage2-live-parity-cpu')
save(d/'kernel-metadata.json',m)

d=r/'sub_n1_0512_clean_stack'
n=load(d/'notebook.ipynb');m=load(d/'kernel-metadata.json')
s=''.join(n['cells'][0]['source'])
if hashlib.sha256(re.search(r"FROZEN_B64 = '([^']+)'",s)[1].encode()).hexdigest()!='2a0cb5f621e46dd060d3035f8468166cdb4212d104abbf83d0dc7610511e83c3':
    raise ValueError('Frozen SHA mismatch')
s=s.replace("_pf_mount('krishnaanchal','casmi26-fiora-runtime-bundle','notebooks')","_pf_mount('krishnaanchal','casmi26-fiora-runtime-mount','datasets')")
lines=[]
for ln in s.splitlines():
    q=re.match(r'^(\s*)assert (.+)$',ln)
    if q:
        t=ast.parse(q[2],mode='exec').body[0] if False else ast.parse('assert '+q[2]).body[0]
        ln=q[1]+f'if not ({ast.unparse(t.test)}): raise RuntimeError('+ (ast.unparse(t.msg) if t.msg else repr('Sub N1 preflight check failed')) +')'
    lines.append(ln)
s='\n'.join(lines).replace("import fiora; assert fiora.__file__","import fiora; print(fiora.__file__)")
m['kernel_sources']=[k for k in m['kernel_sources'] if k!='krishnaanchal/casmi26-fiora-runtime-bundle']
m['dataset_sources']=list(dict.fromkeys(m['dataset_sources']+['krishnaanchal/casmi26-fiora-runtime-mount']))
s+='\n'+'''
_pf_ice = _pf_file(_pf_assets,'ice_runner.py').parent
for name,prefix in [('gen.pt','deef0451'),('inten.pt','c49e330e')]:
    ckpt=_pf_ice/'ckpt'/name
    if not _pf_digest(ckpt).startswith(prefix):
        raise RuntimeError(f'ICEBERG pin mismatch {ckpt}')
'''
n['cells'][0]['source']=s
for c in n['cells']:
    if c['cell_type']=='code':compile(''.join(c['source']),'<n1>','exec')
save(d/'notebook.ipynb',n);save(d/'kernel-metadata.json',m)
pf=r/'exec62_n1_preflight';pf.mkdir(exist_ok=True)
pre=s+'\n'+f'''
for kind, refs in [('datasets',{m['dataset_sources']!r}),('notebooks',{m['kernel_sources']!r})]:
    for ref in refs:
        _pf_mount(*ref.split('/'),kind)
_pf_file(_pf_mount('', 'enveda-CASMI26-molecule-id-mass-spectra','competitions'),'test.parquet')
elapsed=time.monotonic()-_pf_start
if elapsed>=30: raise TimeoutError(f'Preflight exceeded 30 seconds: {{elapsed:.2f}}')
print(f'SUBN1_PREFLIGHT_PASS secs={{elapsed:.2f}}',flush=True)
'''
compile(pre,'<n1-preflight>','exec')
n['cells']=[cell(pre)]
save(pf/'notebook.ipynb',n)
m.update(id='krishnaanchal/casmi26-sub-n1-exec62-cpu-preflight',title='casmi26-sub-n1-exec62-cpu-preflight',enable_gpu=False)
m.pop('machine_shape',None)
save(pf/'kernel-metadata.json',m)
print('M62 and N1 preflight syntax PASS')
