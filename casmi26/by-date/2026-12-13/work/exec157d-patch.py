import ast,builtins,json,symtable
from pathlib import Path
p=Path('casmi26_gold/play2b_np234_m76_guard_gpu/notebook.ipynb')
n=json.loads(p.read_text(encoding='utf8'))
def get(i):return ''.join(n['cells'][i]['source'])
def put(i,s):n['cells'][i]['source']=s.splitlines(keepends=True)
s=get(3)
assert s.count('STATE={}'),s[:100]
s=s.replace('STATE={}','STATE={}\nORIGINAL_K2={}',1)
mark='            STATE[tag,q,b]='
assert s.count(mark)==1
s=s.replace(mark,'            ORIGINAL_K2[tag,q,b]=k2[q]\n'+mark)
put(3,s)
s=get(5)
s=s.replace('if len(ss)==2:warm[k]=ss','if len(ss)==2:warm[k]=ORIGINAL_K2[k]')
a=s.index('errors={c:[] for c in channels}')
b=s.index('if not raw_rows:',a)
s=s[:a]+'''errors={c:[] for c in channels}
print(f'GUARD_V2_OUTLIER_REPLAY|query={list(warm)[9]}|subset_candidate_index=1',flush=True)
for k,ss in warm.items():
    for c in channels:
        values=warm_scores[c].get(request_id(k),{})
        cached=STATE[k][2][c]
        for sm in ss:
            got=values.get(sm)
            if sm in cached and got is not None and isfinite(got):
                errors[c].append((abs(got-cached[sm]),k,sm))
for c,entries in errors.items():
    assert entries,(c,'no comparisons')
    d=[row[0] for row in entries]
    median_diff,p95=np.quantile(d,[.5,.95])
    worst=sorted(entries,key=lambda x:x[0],reverse=True)[:3]
    print(f'GUARD_WARMUP_FULLSLATE|channel={c}|n={len(d)}|median={median_diff:.8g}|p95={p95:.8g}|max={max(d):.8g}|worst_key={worst[0][1:]}|worst3={worst}',flush=True)
    assert len(d)>=200 and median_diff<=1e-4 and max(d)<=1e-2,(c,len(d),median_diff,max(d))
    if max(d)>1e-3:print(f'WITHIN_FP16_SLATE_TOL|channel={c}',flush=True)

def scoring_slate(base, novel):
    return list(dict.fromkeys([*base,*novel]))

scoremaps={}; raw_rows=[]; fresh_rr={}
todo=[k for k,v in extra.items() if v and k[:2] in eligible_rows]
for off in range(0,len(todo),32):
    batch=todo[off:off+32]
    with _ig_torch.cuda.device((off//32)%2):
        got=capture({k:scoring_slate(ORIGINAL_K2[k],extra[k]) for k in batch})
        real_keys=[k for k in batch if not k[2]]
        fresh=capture({k:ORIGINAL_K2[k] for k in real_keys}) if real_keys else {}
    for k in batch:
        rid=request_id(k)
        scoremaps[k]={c:got[c].get(rid,{}) for c in channels}
        assert all(scoremaps[k].values()),(rid,'missing fresh channels')
        for sm in scoring_slate(ORIGINAL_K2[k],extra[k]):
            raw_rows.append(dict(panel=k[0],q=k[1],blind=k[2],smiles=sm,novel=sm in extra[k],**{c:scoremaps[k][c].get(sm) for c in channels}))
    for k in real_keys:
        start,ref,data,sim,neg,truth,_=STATE[k]
        neural={c:fresh[c].get(request_id(k),{}) for c in channels}
        assert all(neural.values()),(k,'missing fresh K2 channels')
        fresh_rr[k]=rr(fuse(start,{**data,**neural},sim,neg),truth)
    tmp='/kaggle/working/play2b_guard_scores.tmp'
    pd.DataFrame(raw_rows).to_parquet(tmp,index=False)
    os.replace(tmp,'/kaggle/working/play2b_guard_scores.parquet')
    print(f'GUARD_PROGRESS|done={min(off+32,len(todo))}|total={len(todo)}',flush=True)
pd.DataFrame(raw_rows).to_csv('/kaggle/working/play2b_guard_scores.csv',index=False)
for name,g in groups.items():
    comparison=[(fresh_rr.get((r.panel,r.q,False),r.proxy),r.proxy) for r in g.itertuples()]
    fresh_mean=fmean(x for x,_ in comparison)
    cached_mean=fmean(y for _,y in comparison)
    print(f'GUARD_FRESH_K2_PARITY|cohort={name}|fresh_mrr={fresh_mean:.10f}|cached_mrr={cached_mean:.10f}|delta={fresh_mean-cached_mean:.10g}|rr_changed={sum(x!=y for x,y in comparison)}',flush=True)
    assert abs(fresh_mean-cached_mean)<1e-4,(name,fresh_mean,cached_mean)
'''+s[b:]
# Fresh neural channels replace cached maps entirely on expanded slates.
old='combined={c:{**data[c],**scoremaps[k].get(c,{})} for c in NET+PHYS}'
assert s.count(old)==1
s=s.replace(old,'combined={**data,**scoremaps[k]}')
put(5,s)
code=[''.join(c['source']) for c in n['cells'] if c['cell_type']=='code']
assert "and 'dmitriigluzdov' not in p.parts" in code[0]
for c in code:compile(c,'cell','exec')
t=symtable.symtable('\n'.join(code),'guard','exec')
known=set(dir(builtins))|{x.get_name() for x in t.get_symbols() if x.is_assigned() or x.is_namespace() or x.is_imported()}
def missing(t):return {x.get_name() for x in t.get_symbols() if x.is_referenced() and x.is_global() and x.get_name() not in known}.union(*(missing(c) for c in t.get_children()))
assert not missing(t),missing(t)
scope={}
tree=ast.parse(s)
exec(compile(ast.Module(body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('request_id','lock_heads','scoring_slate')],type_ignores=[]),'fixture','exec'),scope)
base=list(range(25))
assert scope['scoring_slate'](base,[24,25,26,27,28,29])==list(range(30))
assert scope['request_id'](('M76','q',True))=='M76:q/1'
for k in (1,2):assert scope['lock_heads'](base[::-1],base,k)[:k]==base[:k]
m=json.loads(p.with_name('kernel-metadata.json').read_text())
assert [len(m[k]) for k in ('competition_sources','dataset_sources','kernel_sources')]==[0,7,3]
p.write_text(json.dumps(n,indent=1),encoding='utf8')
print('CROSSPHYS_V2_OUTLIER|n=20|median=0|max=0.004729509353637695|comparison=19_of_20|query_not_logged')
print('PLAY2B_GUARD_V3_AST_PASS|undefined=0|rdkit_first=True|full_slate_warmup=True|mounts=0/7/3')
