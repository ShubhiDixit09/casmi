import ast,base64,builtins,hashlib,json,re,symtable,zlib
from pathlib import Path
root=Path('casmi26_gold')
src=root/'sub_q2_0516_allpol_fioraent'
out=root/'sub_q3_msagg_sparse_allpol'
out.mkdir(exist_ok=True)
log=Path('work/exec115-dissect.log').read_text(encoding='utf-8-sig')
if 'MSAGG_V5_BEST|' not in log:
    log=Path('work/exec115-dissect-resume.log').read_text(encoding='utf-8-sig')
def receipts(tag):
 return [dict(s.split('=',1) for s in ln.split('|')[1:]) for ln in log.splitlines() if ln.startswith(tag+'|')]
weights=receipts('MSAGG_V5_WEIGHTS')[-1]
best=receipts('MSAGG_V5_BEST')[-1]
results=receipts('MSAGG_V5')
if 'PARITY_MAX_DIFF=' not in log or len(results)!=22:raise RuntimeError(f'Incomplete CPU receipt: {len(results)} arms/slices')
if best['alpha']=='None':raise RuntimeError('Winner uses KEEP1 rather than a residual alpha')
winner=next(r for r in results if r['arm']==best['arm'] and r['cohort']=='ALL150')
if float(winner['d_sparse'])<=0:raise RuntimeError('No positive MS-AGG arm')
form=max([r for r in receipts('MSAGG_V5_FORM_GATE') if r['pass']=='True'],key=lambda r:float(r['delta_np']),default=None)
shield,alpha=float(best['shield']),float(best['alpha'])
w=float(form['w']) if form else None
vec=tuple(map(float,weights['full'].split(',')))
assert len(vec)==7
n=json.loads((src/'notebook.ipynb').read_text(encoding='utf-8-sig'))
q1=json.loads((root/'sub_q1_6scorer_fioraneg/notebook.ipynb').read_text(encoding='utf-8-sig'))
def literal(s,name):
 return next(ast.literal_eval(a.value) for a in ast.parse(s).body if isinstance(a,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in a.targets))
def edit(a,b):
 global f
 if f.count(a)!=1:raise ValueError(a[:160])
 f=f.replace(a,b)
frozen=literal(''.join(n['cells'][6]['source']),'FROZEN_B64')
assert hashlib.sha256(frozen.encode()).hexdigest()=='2a0cb5f621e46dd060d3035f8468166cdb4212d104abbf83d0dc7610511e83c3'
# Q2 changed only the embedded worker in VT cell 31. Restore that cell from Q1.
n['cells'][31]['source']=q1['cells'][31]['source']
s=''.join(n['cells'][32]['source']);encoded=literal(s,'_Q1_FUSION_Z')
f=zlib.decompress(base64.b64decode(encoded)).decode()
edit("SPEC_FORM_RULE = ('formula_unlock', 0.2)",f"SPEC_FORM_RULE = None\nMSAGG_WEIGHTS = {vec!r}\nMSAGG_SHIELD = {shield!r}\nMSAGG_ALPHA = {alpha!r}\nMSAGG_FORM_W = {w!r}")
edit("_TAG = 'subq2_allpol_fioraent'","_TAG = 'subq3_msagg_sparse_allpol'")
helper="""
def _q3_sparse_runner(path):
    src=path.read_text()
    a=src.index('def molecule_plan(')
    b=src.index('# ---------------------------------------------------------------------------------------------------- main',a)
    old=src[a:b]
    revised=old.replace("        qm, qp = prep_spectrum(sp)",'''        mz=np.asarray(sp['mz'],float); it=np.asarray(sp['it'],float)
        valid=np.isfinite(mz)&np.isfinite(it)&(mz>0)&(it>0)&(mz<=float(sp['prec'])+2)
        signal=it[valid]
        strong=int(np.count_nonzero(signal>=.02*signal.max())) if len(signal) else 0
        qm, qp = prep_spectrum(sp)''')
    revised=revised.replace("ce_bucket(spectrum_ce(sp))))","ce_bucket(spectrum_ce(sp)),strong))")
    revised=revised.replace('for _, _, ad, ins, ceb in plan:', 'for _, _, ad, ins, ceb, _ in plan:')
    revised=revised.replace('for qm, qp, ad, ins, ceb in plan:', 'for qm, qp, ad, ins, ceb, strong in plan:')
    revised=revised.replace('                sims.append(s)','                sims.append((s,strong))')
    revised=revised.replace('float(np.mean(sims)) if sims else None','sims')
    revised=revised.replace('    return res','''    rich=any(k>=5 for entries in res.values() for _,k in entries)
    return {c:float(np.average([v for v,_ in entries],weights=[
        .25 if rich and k<5 else 1. for _,k in entries])) if entries else None for c,entries in res.items()}''')
    if 'sims.append((s,strong))' not in revised or 'strong))' not in revised or 'for _, _, ad, ins, ceb, _' not in revised:
        raise RuntimeError(f'Unsupported v4g runner layout: {path}')
    patched=src[:a]+revised+src[b:]
    compile(patched,str(path),'exec')
    return patched

def _q3_replace_runner(staged, original, name):
    path=staged/name
    patched=_q3_sparse_runner(original/name)
    if path.is_symlink():path.unlink()
    path.write_text(patched)

def _q3_rank(order,data,sim,formula):
    if sim is None or not isfinite(sim) or sim>=.80 or len(order)<2:return order
    channels=(*NEURAL,'iceberg','glacier','fiora')
    z=[standardize(order,data.get(k,{})) for k in channels]
    total=sum(abs(w) for w,v in zip(MSAGG_WEIGHTS,z) if v)
    if total<=0:return order
    raw={sm:sum(w*d.get(sm,0.) for w,d in zip(MSAGG_WEIGHTS,z))/total for sm in order}
    pred=standardize(order,raw)
    prior=standardize(order,{s:1/(i+1) for i,s in enumerate(order)})
    grouped={}
    for i,sm in enumerate(order):
        k=formula(sm)
        if k and (i or sim<MSAGG_SHIELD):grouped.setdefault(k,[]).append(i)
    result=list(order)
    for slots in grouped.values():
        ordered=sorted(slots,key=lambda i:(-(prior.get(order[i],0.)+MSAGG_ALPHA*pred.get(order[i],0.)),i))
        for dst,source in zip(slots,ordered):result[dst]=order[source]
    if MSAGG_FORM_W is not None and sim<MSAGG_SHIELD:
        groups={}
        for sm in result:
            k=formula(sm)
            if k and sm in pred:groups.setdefault(k,[]).append(pred[sm])
        ev={k:(fmean(v)+max(v))/2 for k,v in groups.items()}
        if len(ev)>1 and pstdev(ev.values())>1e-9:
            mu,sd=fmean(ev.values()),pstdev(ev.values())
            result=[result[i] for i in sorted(range(len(result)),key=lambda i:(-(1/(i+1)+MSAGG_FORM_W*(ev.get(formula(result[i]),mu)-mu)/sd),i))]
    return result

"""
edit('def _run_e143():',helper+'\ndef _run_e143():')
a=f.index("            if _ig_os.path.isfile(",f.index("            _gl_items, _audit['gl_h1n1']"))
b=f.index("            _audit['n_ice_scored']",a)
f=f[:a]+"""            with _ig_TD(prefix='ice-sparse-',dir=str(_root)) as _istage, _ig_TD(prefix='gl-sparse-',dir=str(_root)) as _gstage:
                _xargs=_v9_stage_ice_pkg(_ice_pkg,_istage,str(_assets))
                _igp,_ggp=_ig_Path(_istage),_ig_Path(_gstage)
                _q3_replace_runner(_igp,_ig_Path(_ice_pkg),'ice_runner.py')
                for _entry in _ig_Path(_gl_pkg).iterdir():
                    if _entry.name!='gl_runner.py':
                        (_ggp/_entry.name).symlink_to(_entry,target_is_directory=_entry.is_dir())
                _q3_replace_runner(_ggp,_ig_Path(_gl_pkg),'gl_runner.py')
                _ice_out=_q1_timed('ice',_ice_fuse.run_ice,_istage,_items,workdir=str(_root/'ice_work'),device=_dev,budget_s=_bgt,site=_site_dir,extra_args=_xargs)
                _gl_out=_q1_timed('gl',_gl_fuse.run_gl,_gstage,_gl_items,workdir=str(_root/'gl_work'),device=_dev,budget_s=_bgt,site=_site_dir,wheels=str(_igp/'wheels'),extra_args=_xargs)
"""+f[b:]
edit('if ENABLE_UNANIMOUS_SWAP or SPEC_FORM_RULE is not None:\n            from _fiora_neg_driver import run_scores','if MSAGG_WEIGHTS:\n            from _fiora_neg_driver import run_scores')
a=f.index('            if ENABLE_UNANIMOUS_SWAP or SPEC_FORM_RULE is not None:')
b=f.index('            assert len(_reord)',a)
f=f[:a]+"""            _channel_map=dict(zip(NEURAL,_neural))
            _channel_map.update(iceberg=_id,glacier=_gd,fiora=_fiora_q2.get(_mid,{}))
            _reord=_q3_rank(_reord,_channel_map,_direct_lib_sim.get(_mid),lambda sm:_identify(sm)[1] or None)
            if _direct_lib_sim.get(_mid,1.)>=MSAGG_SHIELD and _reord[0]!=_top25[0]:
                raise RuntimeError('Q3 shield violation')
"""+f[b:]
edit("        if not ENABLE_UNANIMOUS_SWAP and (SPEC_FORM_RULE is None or SPEC_FORM_RULE[0]=='formula_keep') and _audit['rank1_flips']:raise RuntimeError('Q2 rank 1 changed with swap disabled')","        print(f'Q3_MSAGG|shield={MSAGG_SHIELD}|alpha={MSAGG_ALPHA}|spec_form={MSAGG_FORM_W}|rank1_flips={_audit[\"rank1_flips\"]}',flush=True)")
compile(ast.parse(f),'q3-overlay','exec')
scope=symtable.symtable(f,'q3-overlay','exec')
known=set(dir(builtins))|{'__name__','__file__','_q1_mounts','_q1_physics','_q1_global_start','_q1_peak_vram'}
known|={x.get_name() for x in scope.get_symbols() if x.is_assigned() or x.is_imported() or x.is_namespace()}
def undef(t):
 bad={(t.get_name(),x.get_name()) for x in t.get_symbols() if x.is_referenced() and x.is_global() and x.get_name() not in known}
 for child in t.get_children():bad|=undef(child)
 return bad
assert not undef(scope),undef(scope)
# Exercise the exact runtime source patches against both locally audited v4g workers.
functions=[x for x in ast.parse(f).body if isinstance(x,ast.FunctionDef) and x.name=='_q3_sparse_runner']
ns={};exec(compile(ast.Module(body=functions,type_ignores=[]),'sparse-fixture','exec'),ns)
for channel in ('ice','gl'):ns['_q3_sparse_runner'](root/'xray_0465/assets'/f'{channel}_runner.py')
n['cells'][32]['source']=s.replace(encoded,base64.b64encode(zlib.compress(f.encode(),9)).decode()).splitlines(keepends=True)
for i,c in enumerate(n['cells']):
 if c['cell_type']=='code':compile(ast.parse(''.join(c['source'])),f'cell{i}','exec')
m=json.loads((src/'kernel-metadata.json').read_text())
assert [len(m[k]) for k in ('competition_sources','dataset_sources','kernel_sources')]==[1,21,2]
m.update(id='krishnaanchal/casmi26-sub-q3-msagg-sparse-allpol',title='casmi26-sub-q3-msagg-sparse-allpol')
(out/'notebook.ipynb').write_text(json.dumps(n,indent=1,ensure_ascii=False),encoding='utf-8')
(out/'kernel-metadata.json').write_text(json.dumps(m,indent=2))
print(f'SUBQ3_STAGE_AST_PASS|undefined=0|k0_sha=PASS|sparse=True|fiora_cos=True|msagg=True|shield={shield:.2f}|alpha={alpha:.2f}|spec_form={w if w is not None else False}')

