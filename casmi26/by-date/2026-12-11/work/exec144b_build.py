import ast,base64,zlib,json,hashlib,symtable,builtins,math,statistics
from pathlib import Path
r=Path('casmi26_gold'); q=r/'sub_q6_q4_swap70'; d=r/'sub_q7_q6_unan8090'
nb=json.loads((q/'notebook.ipynb').read_text(encoding='utf8'))
remote=json.loads(next(Path('work/exec136-remote').glob('*.ipynb')).read_text(encoding='utf8'))
def cell(n,i):return ''.join(n['cells'][i]['source'])
assert [cell(nb,i) for i in range(len(nb['cells']))]==[cell(remote,i) for i in range(len(remote['cells']))]
def lit(s,k):return next(ast.literal_eval(n.value) for n in ast.parse(s).body if isinstance(n,ast.Assign) and any(getattr(t,'id','')==k for t in n.targets))
def fn(s,k):return next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name==k)
outer=cell(nb,32);blob=lit(outer,'_Q1_FUSION_Z');old=zlib.decompress(base64.b64decode(blob)).decode()
assert hashlib.sha256(lit(cell(nb,6),'FROZEN_B64').encode()).hexdigest()=='2a0cb5f621e46dd060d3035f8468166cdb4212d104abbf83d0dc7610511e83c3'
v12=cell(json.loads(next(Path('work/exec141-remote').glob('*.ipynb')).read_text(encoding='utf8')),0)
assert lit(v12,'NEURAL')==lit(old,'NEURAL')==('v10','v9','v7_crossphys','v11')
ref=ast.get_source_segment(v12,fn(v12,'swap_low'))
assert 'strict_six=True' in v12
src=old
def edit(a,b):
 global src
 assert src.count(a)==1,a
 src=src.replace(a,b,1)
helpers=ref.replace('def swap_low(','def _v12_swap_low(',1)+'''

def _q7_dispatch(sim):
    return sim is not None and isfinite(sim) and sim < .90


def _q7_unan8090(order,data,sim,formula,identity):
    if not _q7_dispatch(sim) or sim < MSAGG_SHIELD:
        return order
    if not all(any(v is not None and isfinite(v) for v in data.get(k,{}).values()) for k in NEURAL):
        return order
    return _v12_swap_low(order,data,sim,formula,identity,False,tau=.30,limit=.90,strict_six=True)


'''
edit('def _q4_selftest():',helpers+'def _q4_selftest():')
edit("    print('SUBQ6_UNLOCKED_SELFTEST_PASS|shield=0.80|swap=True|swap_shield=0.70|tau=0.30',flush=True)",'''    scored={}
    _q3_stack(order,evidence,.75,same_formula,str,False,True,None,scored)
    if not scored.get('msagg') or scored.get('swap'):
        raise RuntimeError('Q7 .75 MS-AGG fixture failed')
    six={k:dict(zip(order,[0.,0.,3.,0.])) for k in (*NEURAL,'iceberg','glacier')}
    all_formula=lambda _: 'A'
    if not _q7_dispatch(.85) or _q7_unan8090(order,six,.85,all_formula,str)!=[order[2],order[0],order[1],order[3]]:
        raise RuntimeError('Q7 six-vote promotion failed')
    five={**six,'v11':dict(zip(order,[3.,0.,0.,0.]))}
    if _q7_unan8090(order,five,.85,all_formula,str)!=order:
        raise RuntimeError('Q7 five-vote veto failed')
    for sim in (.90,None,float('nan'),float('inf')):
        if _q7_dispatch(sim) or _q7_unan8090(order,six,sim,all_formula,str)!=order:
            raise RuntimeError('Q7 hard-lock fixture failed')
    print('SUBQ7_UNLOCKED_SELFTEST_PASS|msagg_shield=0.80|swap70=True|unan8090=True|voters=V10,V9,CrossPhys,V11,ICE,GL|tau=0.30|lock90=True',flush=True)''')
edit('            if len(_cands) >= 2:\n                _top25_by_mid', '            if len(_cands) >= 2 and _q7_dispatch(_direct_lib_sim.get(_mid)):\n                _top25_by_mid')
edit("            _fx=run_scores(_req,_test_pq,'q2_vote')","            _fx=run_scores(_req,_test_pq,'q2_vote') if _req else {}")
edit('            _neural=(_v10d,_v9d,_cd,_v11d)\n','''            _neural=(_v10d,_v9d,_cd,_v11d)
            _sim_q7=_direct_lib_sim.get(_mid)
            if not _q7_dispatch(_sim_q7):
                _new_preds.append(getattr(_row,_col))
                continue
            if _sim_q7>=MSAGG_SHIELD:
                _six=dict(zip(NEURAL,_neural),iceberg=_id,glacier=_gd)
                _q7_order=_q7_unan8090(_top25,_six,_sim_q7,lambda sm:_identify(sm)[1] or None,_swap_key)
                assert sorted(_q7_order)==sorted(_top25)
                if _q7_order!=_top25:
                    _audit['n_5p_reranked']+=1
                    _audit['n_5p_r1_moved']+=1
                    _new_preds.append(_sep.join(_q7_order+_cands[25:]))
                else:
                    _new_preds.append(getattr(_row,_col))
                continue
''')
edit("        if not _is_rerun:\n            assert _audit['n_v10_scored']", "        if not _is_rerun and _top25_by_mid:\n            assert _audit['n_v10_scored']")
for k in ('_q3_rank','_q3_stack'):
 assert ast.dump(fn(src,k))==ast.dump(fn(old,k))
a='            if _mid in _lib_protected_mids or not all(';b='        _out_df = _sub_orig.copy()'
assert src[src.index(a):src.index(b)]==old[old.index(a):old.index(b)]
assert src.count('submission_pre_e160.csv')==old.count('submission_pre_e160.csv')==1
names=['NEURAL','MSAGG_WEIGHTS','MSAGG_NEG_WEIGHTS','MSAGG_SHIELD','MSAGG_ALPHA','MSAGG_FORM_W','ENABLE_UNANIMOUS_SWAP','SWAP_SIM_SHIELD','SWAP_TAU','_LIB_GUARD']
scope={k:lit(src,k) for k in names};assert all(v==lit(old,k) for k,v in scope.items())
scope.update(_ig_math=math,isfinite=math.isfinite,fmean=statistics.fmean,pstdev=statistics.pstdev)
exec(compile(ast.Module(body=[fn(src,k) for k in ('standardize','_q3_rank','_q3_stack','_v12_swap_low','_q7_dispatch','_q7_unan8090','_q4_selftest')],type_ignores=[]),'fixture','exec'),scope)
scope['_q4_selftest']()
compile(src,'q7-fusion','exec')
t=symtable.symtable(src,'q7','exec')
known=set(dir(builtins))|{'_q1_mounts','_q1_physics','_q1_global_start','_q1_peak_vram'}|{s.get_name() for s in t.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
def missing(t):return {s.get_name() for s in t.get_symbols() if s.is_global() and s.is_referenced() and s.get_name() not in known}.union(*(missing(c) for c in t.get_children()))
assert not missing(t),missing(t)
nb['cells'][32]['source']=outer.replace(blob,base64.b64encode(zlib.compress(src.encode(),9)).decode(),1).splitlines(keepends=True)
assert [i for i in range(len(nb['cells'])) if cell(nb,i)!=cell(remote,i)]==[32]
for i,c in enumerate(nb['cells']):
 if c['cell_type']=='code':compile(cell(nb,i),f'cell{i}','exec')
m=json.loads((q/'kernel-metadata.json').read_text())
assert [len(m[k]) for k in ('competition_sources','dataset_sources','kernel_sources')]==[1,21,2]
assert m['enable_gpu'] is True and m['enable_internet'] is False and m['machine_shape']=='NvidiaTeslaT4' and nb['metadata']['kernelspec']['name']=='python3'
slug='casmi26-sub-q7-q6-unan8090';m.update(id='krishnaanchal/'+slug,title=slug)
d.mkdir(exist_ok=True)
(d/'notebook.ipynb').write_text(json.dumps(nb,indent=1,ensure_ascii=False),encoding='utf8')
(d/'kernel-metadata.json').write_text(json.dumps(m,indent=2),encoding='utf8')
print('SUBQ7_PUSH_AST_PASS|undefined=0|k0_sha=PASS|msagg_shield=0.80|unan8090=True|voters=V12_EXACT|q6_lt80_intact=True|fallback_intact=True')

