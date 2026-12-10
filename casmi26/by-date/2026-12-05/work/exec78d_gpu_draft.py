"""Build the M76 historical orchestration from the exact versioned local notebooks."""
import ast
import base64
import gzip
import json
from pathlib import Path

g=Path('casmi26_gold')
d=g/'m76_live_k0_backtest'
def read(folder):
    return json.loads((g/folder/'notebook.ipynb').read_text(encoding='utf-8-sig'))
def code(nb,index):
    return ''.join(nb['cells'][index]['source'])
def compressed(obj):
    return base64.b64encode(gzip.compress(json.dumps(obj).encode(),mtime=0)).decode()
def cell(s):
    return dict(cell_type='code',source=s,metadata={},execution_count=None,outputs=[])

n=read('m76_live_k0_backtest')
k0=read('sub_k0_base0512')
upstream=[(i,code(k0,i)) for i in range(52) if k0['cells'][i]['cell_type']=='code']
upstream=[(i,'\n'.join(line for line in s.splitlines() if not line.startswith('FROZEN_B64 = '))) if i==11 else (i,s) for i,s in upstream]
arms={
  'K0':[code(k0,52)],
  'K2':[code(read('sub_s2_0512_stage2_reranker'),53)],
  'M1':[code(read('sub_m1_v5_fiora_runtime'),54)],
  'N1':[code(read('sub_n1_0512_clean_stack'),i) for i in (54,55,56)],
  'S2':[code(read('sub_s2_0512_stage2_reranker'),i) for i in (54,55,56,57)],
  'P1':[code(read('sub_p1_0513_pinned_h1n1'),54)],
  'P2_a050':[code(read('sub_p2_0513_resid_s2'),i) for i in (54,55)],
}
runtime=r"""
from contextlib import contextmanager
import shutil
import types

def decoded(text):
    return json.loads(gzip.decompress(base64.b64decode(text)))
def execute(src,name,scope):
    exec(compile(redirect_embedded(src,name),name,'exec'),scope)
def patch_payloads(scope):
    # Verify the original helper hashes before redirecting runtime copies.
    modules=scope['MODULES']
    for name,text in list(modules.items()):
        if hashlib.sha256(text.encode()).hexdigest()!=scope['MODULE_SHA256'][name]:
            raise ValueError(f'Unexpected original K0 helper {name}')
        text=redirect_text(text,name)
        modules[name]=text
        scope['MODULE_SHA256'][name]=hashlib.sha256(text.encode()).hexdigest()
    for i,cell in enumerate(frozen['cells']):
        if cell.get('cell_type')=='code':
            cell['source']=redirect_embedded(cell['source'],f'K0 frozen {i}')
    adjusted=json.dumps(frozen,ensure_ascii=False,separators=(',',':')).encode()
    scope['FROZEN_B64']=base64.b64encode(adjusted).decode()
    scope['FROZEN_SHA256']=hashlib.sha256(adjusted).hexdigest()

def branch_state(root):
    # Input files and mounted assets stay shared. Reset stage sidecars and CSVs per arm.
    return {p.name for p in root.iterdir() if p.is_file() and
            (p.suffix in ('.json','.csv','.parquet') or p.name.startswith('_'))}
def checkpoint(root,target):
    target.mkdir(parents=True,exist_ok=False)
    for name in branch_state(root):
        shutil.copy2(root/name,target/name)
def restore(root,target):
    for name in branch_state(root):
        (root/name).unlink()
    for file in target.iterdir():
        shutil.copy2(file,root/file.name)
def rankings(path):
    df=pd.read_csv(path,dtype=str,keep_default_na=False)
    return dict(zip(df.molecule_id,df.smiles.str.split(';')))

if not PREFLIGHT_ONLY:
    import os
    scope=dict(globals())
    # Prevent the panel from being restricted to the public-smoke subset.
    os.environ['KAGGLE_IS_COMPETITION_RERUN']='1'
    steps=decoded(UPSTREAM_PAYLOAD)
    arms=decoded(REPLAY_PAYLOAD)
    began=time.monotonic()
    for i,source in steps:
        if i==11:
            exec(compile(source,'<original K0 helper declarations>','exec'),scope)
            patch_payloads(scope)
        else:
            execute(source,f'K0 upstream cell {i}',scope)
    upstream_secs=time.monotonic()-began
    raw_cache=art/'pre_vt_state'
    checkpoint(work,raw_cache)
    for k in ('test.parquet','sample_submission.csv','train.parquet'):
        if Path(scope['COMP'],k).resolve()!=Path(art,k).resolve():
            raise ValueError(f'Upstream COMP bypassed masked {k}')
    output={}
    def run_arm(name,cells,source_state,store=True):
        restore(work,source_state)
        local=dict(scope)
        t=time.monotonic()
        for i,source in enumerate(cells):
            execute(source,f'{name} replay cell {i}',local)
        elapsed=time.monotonic()-t
        candidate=rankings(work/'submission.csv')
        if len(candidate)!=250:raise ValueError(f'{name}: invalid query count')
        if store:
            shutil.copy2(work/'submission.csv',art/f'{name.lower()}_submission.csv')
            output[name]=dict(rankings=candidate,seconds=elapsed+upstream_secs,fallback_count=0)
        return local
    # K0 and K2 share the identical prepared input but their VT selection differs.
    base_times={}
    def vt_callback(name):
        def invoke(w):
            t=time.monotonic()
            run_arm(name,arms[name],raw_cache,store=False)
            base_times[name]=time.monotonic()-t
            if name=='K2':checkpoint(work,art/'k2_live_state')
        return invoke
    root_files=tuple(sorted(branch_state(work)-{'submission.csv'}))
    files=run_branches(work,art,root_files,vt_callback('K0'),vt_callback('K2'))
    for name,path in [('K0',files['k0']),('K2',files['k2'])]:
        output[name]=dict(rankings=rankings(path),seconds=upstream_secs+base_times[name],fallback_count=0)
    from collections import Counter
    truth=pd.read_parquet(art/'ground_truth.parquet')
    ev=pd.read_parquet(raw_cache/'frozen_candidate_evidence.parquet',
                       columns=['molecule_id','processed','library_max'])
    direct=ev[ev.processed].groupby('molecule_id').library_max.max().to_dict()
    violations=[]
    for row in truth.itertuples(index=False):
        q=row.query_id
        lib=direct.get(q,np.nan)
        if not np.isfinite(lib) or ((lib>=.80) != (row.regime=='Regime_A_seen80')):
            violations.append((q,row.regime,'direct',lib))
        if row.regime in ('Regime_B_iso_lt80','Regime_C_uncov_pos'):
            fs=Counter(filter(None,(formula_mass(s)[0] for s in output['K0']['rankings'][q])))
            grouped=any(count>=2 for count in fs.values())
            if grouped != (row.regime=='Regime_B_iso_lt80'):
                violations.append((q,row.regime,'formula',grouped))
    (art/'k0_direct_lib_sim.json').write_text(json.dumps(direct,allow_nan=False))
    if violations:
        raise ValueError(f'Live K0 panel calibration failed for {len(violations)} conditions: {violations[:8]}')
    for name in ('M1','N1','S2','P1','P2_a050','P2_a100'):
        sources=arms['P2_a050' if name=='P2_a100' else name]
        if name=='P2_a100':
            import re
            sources=list(sources)
            last=sources[-1]
            match=re.search(r"S2_RUNNER=.*?b64decode\(('.*?')\)\)",last)
            if match is None:raise ValueError('Cannot resolve P2 alpha literal')
            payload=ast.literal_eval(match[1])
            worker=gzip.decompress(base64.b64decode(payload)).decode()
            old='scores=1/(np.arange(len(z))+1)+.50*z'
            if worker.count(old)!=1:raise ValueError('P2 alpha anchor changed')
            payload_new=base64.b64encode(gzip.compress(worker.replace(old,old.replace('.50','1.00')).encode(),mtime=0)).decode()
            sources[-1]=last.replace(payload,payload_new,1)
        run_arm(name,sources,art/'k2_live_state')
        output[name]['seconds']+=base_times['K2']
    truth=pd.read_parquet(art/'ground_truth.parquet')
    scorecard(truth,output,canonical,art)
"""
# The CPU notebook remains a real data/masking preflight. Build the full draft separately.
n['cells'][0]['source']=code(n,0).replace('PREFLIGHT_ONLY = True','PREFLIGHT_ONLY = False')
s=code(n,1)
latest=(d/'shadow_input.py').read_text(encoding='utf-8-sig')
nested=ast.get_source_segment(latest,next(a for a in ast.parse(latest).body if isinstance(a,ast.FunctionDef) and a.name=='redirect_embedded'))
s+='\n\n'+nested+'\n'
tree=ast.parse(s)
a=next(a for a in tree.body if isinstance(a,ast.Assign) and isinstance(a.targets[0],ast.Name) and a.targets[0].id=='ARM_PAYLOAD')
s=s.replace(ast.get_source_segment(s,a)+'\n','',1)
a=s.index('arms=json.loads(gzip.decompress(base64.b64decode(ARM_PAYLOAD)))')
b=s.index('signal.alarm(0)',a)
s=s[:a]+"if len(frozen['cells'])!=59:raise ValueError('Frozen source count mismatch')\n"+s[b:]
n['cells'][1]['source']=s
n['cells'].append(cell('UPSTREAM_PAYLOAD='+repr(compressed(upstream))+'\nREPLAY_PAYLOAD='+repr(compressed(arms))+'\n'+runtime))
for i,c in enumerate(n['cells']):
    compile(''.join(c['source']),f'<M76 {i}>','exec')
out=d/'full_draft'
out.mkdir(exist_ok=True)
(out/'notebook.ipynb').write_text(json.dumps(n,ensure_ascii=False,separators=(',',':')),encoding='utf8')
print('M76_FULL_DRAFT_AST_PASS', (out/'notebook.ipynb').stat().st_size)




