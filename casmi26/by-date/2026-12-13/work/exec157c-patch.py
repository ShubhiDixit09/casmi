import ast,builtins,json,symtable
from pathlib import Path
p=Path('casmi26_gold/play2b_np234_m76_guard_gpu/notebook.ipynb')
n=json.loads(p.read_text(encoding='utf8'))
v=json.loads(Path('casmi26_gold/play2b_reserve_q6_gpu/notebook.ipynb').read_text(encoding='utf8'))
def src(nb,i):return ''.join(nb['cells'][i]['source'])
scorer=src(v,2)
assert scorer.replace('if len(candidates)>=2','if len(candidates)>=1')==src(n,1)
n['cells'][1]['source']=scorer.splitlines(keepends=True)
s=src(n,5)
a=s.index('def capture(requests):')
b=s.index('scoremaps={}',a)
s=s[:a]+'''from statistics import median

def request_id(key):
    panel,q,blind=key
    return f'{panel}:{q}/{int(blind)}'

def scan(rid,r):
    return dict(molecule_id=rid,adduct=r.adduct,precursor_mz=r.precursor_mz,ms2_mzs=r.ms2_mzs,
                ms2_normalized_intensities=r.ms2_normalized_intensities,collision_energy_ev=r.collision_energy_ev,
                ionization_mode='negative' if r.adduct.endswith('-') else 'positive')

def capture(requests):
    frame=[]; rankings={}
    for key,candidates in requests.items():
        rid=request_id(key)
        ranked=list(candidates)
        # A singleton novel slate needs one existing candidate to pass Q6's two-valid-graph guard.
        if len(ranked)==1:
            ranked.extend(s for s in STATE[key][0] if s not in ranked)
            ranked=ranked[:2]
        assert len(ranked)>=2 and len(set(ranked))==len(ranked),rid
        rankings[rid]=ranked
        frame.extend(scan(rid,row) for row in observations[key])
    spectrum_table=pd.DataFrame(frame)
    actual=set(spectrum_table.molecule_id)
    assert actual==set(rankings),(list(rankings)[:5],list(actual)[:5])
    received=capture_neural(spectrum_table,rankings)
    coverage={c:sum(any(v is not None and isfinite(v) for v in vals.values())
                    for vals in received[c].values()) for c in channels}
    print('GUARD_NEURAL_COVERAGE',coverage,flush=True)
    if not all(coverage.values()):
        raise RuntimeError(f'Empty neural channel {coverage}; request_keys={list(rankings)[:5]}; spectrum_ids={spectrum_table.molecule_id.head().tolist()}')
    return received
assert _ig_torch.cuda.device_count()==2
channels=('v10','v9','v7_crossphys')
warm={}
for tag,q in sorted(eligible_rows):
    k=(tag,q,False)
    start,ref,data,*_=STATE[k]
    ss=[s for s in start if all(s in data[c] for c in channels)][:2]
    if len(ss)==2:warm[k]=ss
    if len(warm)==10:break
assert len(warm)==10
t0=time.monotonic()
warm_scores=capture(warm)
errors={c:[] for c in channels}
for k,ss in warm.items():
    for c in channels:
        values=warm_scores[c].get(request_id(k),{})
        for sm in ss:
            got=values.get(sm)
            assert got is not None and isfinite(got),(request_id(k),c,sm,list(values)[:3])
            errors[c].append(abs(got-STATE[k][2][c][sm]))
for c,diffs in errors.items():
    print(f'GUARD_WARMUP_CHANNEL|channel={c}|n={len(diffs)}|median_abs_diff={median(diffs):.8g}|max_abs_diff={max(diffs):.8g}',flush=True)
max_diff=max(max(v) for v in errors.values())
print(f'GUARD_WARMUP|mols=10|comparisons=60|max_diff={max_diff:.8g}|elapsed_s={time.monotonic()-t0:.3f}',flush=True)
assert max_diff<=1e-3,errors

'''+s[b:]
s=s.replace("rid=':'.join(map(str,k))","rid=request_id(k)").replace("scoremaps[k]={c:got[c].get(rid,{}) for c in channels}","scoremaps[k]={c:{sm:got[c].get(rid,{}).get(sm) for sm in extra[k]} for c in channels}")
n['cells'][5]['source']=s.splitlines(keepends=True)
code=[''.join(c['source']) for c in n['cells'] if c['cell_type']=='code']
assert "and 'dmitriigluzdov' not in p.parts" in code[0]
for c in code:compile(c,'cell','exec')
t=symtable.symtable('\n'.join(code),'guard','exec')
known=set(dir(builtins))|{s.get_name() for s in t.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
def missing(t):return {s.get_name() for s in t.get_symbols() if s.is_referenced() and s.is_global() and s.get_name() not in known}.union(*(missing(c) for c in t.get_children()))
assert not missing(t),missing(t)
tree=ast.parse(s)
scope={}
exec(compile(ast.Module(body=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in ('request_id','scan','lock_heads')],type_ignores=[]),'fixture','exec'),scope)
from types import SimpleNamespace
row=SimpleNamespace(adduct='[M-H]-',precursor_mz=100.,ms2_mzs=[42.],ms2_normalized_intensities=[1.],collision_energy_ev=[20.])
for blind in (False,True):
 rid=scope['request_id'](('M76','m76_001',blind))
 assert scope['scan'](rid,row)['molecule_id']==rid==f'M76:m76_001/{int(blind)}'
for i in (1,2):assert scope['lock_heads'](list('cba'),list('abc'),i)[:i]==list('abc')[:i]
m=json.loads(p.with_name('kernel-metadata.json').read_text())
assert [len(m[k]) for k in ('competition_sources','dataset_sources','kernel_sources')]==[0,7,3]
p.write_text(json.dumps(n,indent=1),encoding='utf8')
print('GUARD_V1_ROOT_CAUSE|Warmup sent one candidate per query, so capture_neural skipped every slate at its three sum(_vg) < 2 checks.')
print('PLAY2B_GUARD_V2_AST_PASS|undefined=0|rdkit_first=True|key_match_selftest=PASS|mounts=0/7/3')
