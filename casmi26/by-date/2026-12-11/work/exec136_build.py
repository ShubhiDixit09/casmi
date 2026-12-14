import ast,base64,zlib,json,hashlib,symtable,builtins,math,statistics
from pathlib import Path
r=Path('casmi26_gold'); q=r/'sub_q4_timstof_sqrt_msagg'; d=r/'sub_q6_q4_swap70'
nb=json.loads((q/'notebook.ipynb').read_text(encoding='utf8'))
remote=json.loads(next(Path('work/exec126-q4-remote').glob('*.ipynb')).read_text(encoding='utf8'))
def cell(n,i):return ''.join(n['cells'][i]['source'])
assert [cell(nb,i) for i in range(len(nb['cells']))]==[cell(remote,i) for i in range(len(remote['cells']))]
def lit(s,k):return next(ast.literal_eval(n.value) for n in ast.parse(s).body if isinstance(n,ast.Assign) and any(getattr(t,'id','')==k for t in n.targets))
outer=cell(nb,32); blob=lit(outer,'_Q1_FUSION_Z'); old=zlib.decompress(base64.b64decode(blob)).decode()
frozen=lit(cell(nb,6),'FROZEN_B64')
assert hashlib.sha256(frozen.encode()).hexdigest()=='2a0cb5f621e46dd060d3035f8468166cdb4212d104abbf83d0dc7610511e83c3'
def fn(s,k):return next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name==k)
v8=cell(json.loads(next(Path('work/exec134-cpu-remote').glob('*.ipynb')).read_text(encoding='utf8')),0)
swap=ast.get_source_segment(old,fn(old,'_q3_stack'))
tail=swap[swap.index('    if not swap_enabled'):]
expected=tail.replace('if not swap_enabled or sim is None or not isfinite(sim) or sim>=SWAP_SIM_SHIELD or len(result)<2:', 'if sim >= .70 or len(result) < 2:').replace('SWAP_TAU','.30')
assert ast.get_source_segment(v8,fn(v8,'swap_low')).split('\n',1)[1]==expected
assert lit(old,'SWAP_SIM_SHIELD')==.70 and lit(old,'SWAP_TAU')==.30 and lit(old,'MSAGG_WEIGHTS')[3]==0 and 'v11' in lit(old,'NEURAL')
assert 'keys=(*NEURAL,*physics)' in swap
src=old
def edit(a,b):
 global src
 assert src.count(a)==1
 src=src.replace(a,b,1)
edit('ENABLE_UNANIMOUS_SWAP = False','ENABLE_UNANIMOUS_SWAP = True')
test=ast.get_source_segment(old,fn(old,'_q4_selftest'))
edit(test,test[:test.rindex('    print(')]+'''    same_formula=form
    evidence={k:dict(zip(order,[0.,.55,2.,-2.])) for k in NEURAL}
    swapped={}
    _q3_stack(order,evidence,.50,same_formula,str,False,True,None,swapped)
    if not swapped.get('swap') or swapped.get('swap_active')!=4:
        raise RuntimeError('Q6 four-channel swap fixture failed')
    for sim in (.75,.80,None):
        receipt={}
        ranked=_q3_stack(order,evidence,sim,same_formula,str,False,True,None,receipt)
        if receipt.get('swap') or ranked!=_q3_rank(order,evidence,sim,same_formula):
            raise RuntimeError('Q6 swap shield fixture failed')
        if sim in (.80,None) and ranked!=order:
            raise RuntimeError('Q6 MS-AGG shield fixture failed')
    print('SUBQ6_UNLOCKED_SELFTEST_PASS|shield=0.80|swap=True|swap_shield=0.70|tau=0.30',flush=True)''')
names=['NEURAL','MSAGG_WEIGHTS','MSAGG_NEG_WEIGHTS','MSAGG_SHIELD','MSAGG_ALPHA','MSAGG_FORM_W','ENABLE_UNANIMOUS_SWAP','SWAP_SIM_SHIELD','SWAP_TAU']
scope={k:lit(src,k) for k in names}
scope.update(_ig_math=math,isfinite=math.isfinite,fmean=statistics.fmean,pstdev=statistics.pstdev)
exec(compile(ast.Module(body=[fn(src,k) for k in ('standardize','_q3_rank','_q3_stack','_q4_selftest')],type_ignores=[]),'fixture','exec'),scope)
scope['_q4_selftest']()
t=symtable.symtable(src,'q6','exec')
known=set(dir(builtins))|{'_q1_mounts','_q1_physics','_q1_global_start','_q1_peak_vram'}|{s.get_name() for s in t.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
def missing(t):return {s.get_name() for s in t.get_symbols() if s.is_global() and s.is_referenced() and s.get_name() not in known}.union(*(missing(c) for c in t.get_children()))
assert not missing(t),missing(t)
compile(src,'fusion','exec')
nb['cells'][32]['source']=outer.replace(blob,base64.b64encode(zlib.compress(src.encode(),9)).decode(),1).splitlines(keepends=True)
assert [i for i in range(len(nb['cells'])) if cell(nb,i)!=cell(remote,i)]==[32]
for i,c in enumerate(nb['cells']):
 if c['cell_type']=='code':compile(cell(nb,i),f'cell{i}','exec')
m=json.loads((q/'kernel-metadata.json').read_text())
assert [len(m[k]) for k in ('competition_sources','dataset_sources','kernel_sources')]==[1,21,2]
assert m['enable_gpu'] is True and m['enable_internet'] is False and m['machine_shape']=='NvidiaTeslaT4' and nb['metadata']['kernelspec']['name']=='python3'
slug='casmi26-sub-q6-q4-swap70';m.update(id='krishnaanchal/'+slug,title=slug)
d.mkdir(exist_ok=True)
(d/'notebook.ipynb').write_text(json.dumps(nb,indent=1,ensure_ascii=False),encoding='utf8')
(d/'kernel-metadata.json').write_text(json.dumps(m,indent=2),encoding='utf8')
print('Q6_SWAP_LOGIC_MATCH=True')
print('SUBQ6_PUSH_AST_PASS|undefined=0|k0_sha=PASS|shield=0.80|swap=True|swap_shield=0.70|tau=0.30|q4_guards_intact=True|fallback_intact=True')


