import ast,base64,gzip,hashlib,json
from pathlib import Path
root=Path('casmi26_gold')
p1=root/'sub_p1_0513_pinned_h1n1'
s2=root/'sub_s2_0512_stage2_reranker'
old=root/'exec67_s2_live_cpu'
def get(d):return json.loads((d/'notebook.ipynb').read_text(encoding='utf8'))
def src(n,i):return ''.join(n['cells'][i]['source'])
def packed(s):return base64.b64encode(gzip.compress(s.encode(),mtime=0)).decode()
def cell(s):return dict(cell_type='code',source=s,metadata={},execution_count=None,outputs=[])
def setvar(s,k,v):
 a=next(a for a in ast.parse(s).body if isinstance(a,ast.Assign) and isinstance(a.targets[0],ast.Name) and a.targets[0].id==k)
 old=ast.get_source_segment(s,a.value)
 return s.replace(old,repr(v),1)
def getvar(s,k):
 return ast.literal_eval(next(a.value for a in ast.parse(s).body if isinstance(a,ast.Assign) and isinstance(a.targets[0],ast.Name) and a.targets[0].id==k))
p=get(p1);c=get(old);b=get(s2)
cpu=src(c,1)
h1=getvar(cpu,'H1')
h1=h1.replace('if mid not in q or mid not in eligible:', 'if mid not in q:').replace('float(eligible[mid]) >= .90','float(eligible.get(mid, math.inf)) >= .80').replace('spectra.molecule_id.isin(eligible.index.astype(str)) & spectra.adduct.isin(POS)','spectra.adduct.isin(POS)').replace('rank1_changed_lt90','rank1_changed_lt80').replace('rank1_changed_ge90','rank1_changed_ge80')
assert '>= .80' in h1 and 'score=1/(np.asarray(ids)+1)+w*(.5*z(a)+.5*z(b))' in h1
fiora_cell=src(b,53)
# Capture raw scores with the existing negative worker while keeping P1 reranking policy.
sd=getvar(cpu,'SDR')
a=sd.index('        new=order_tail')
bidx=sd.index('    pd.DataFrame(neural_rows',a)
sd=sd[:a]+sd[bidx:]
a=sd.index("    tmp=work/'n1_sdr.tmp'")
bidx=sd.index('    del net,v3',a)
sd=sd[:a]+sd[bidx:]
sd=sd.replace("    revised=[]\n","").replace("            revised.append(listing)\n","")
sd=sd.replace("print(f'[n1-sdr] changed={changed} rank1_changed=0 secs={time.monotonic()-start:.2f}',flush=True)","print(f'[p2-neural] raw_rows={len(neural_rows)} secs={time.monotonic()-start:.2f}',flush=True)")
sd=sd.replace('def n1_sdr():','def capture_neural():')
runner=getvar(cpu,'RUNNER')
a=runner.index('def predict_order(');z=runner.index('def assemble_live_raw',a)
runner=runner[:a]+"""def residual_scores(h, transform, models):
    x=transform(h)
    ranks=[]
    for pair in models:
        for model in pair:
            scores=np.asarray(model.predict(x),float)
            if scores.shape!=(len(h),) or not np.isfinite(scores).all():
                raise ValueError('Invalid Stage-2 prediction')
            ranks.append(pd.Series(scores).rank(pct=True).to_numpy())
    if len(ranks)!=10:
        raise ValueError('Expected ten models')
    mean=np.mean(ranks,axis=0)
    z=(mean-mean.mean())/max(float(mean.std()),1e-8)
    return z

"""+runner[z:]
runner=runner.replace("    direct = json.loads((work/'s2_direct_lib_sim.json').read_text())","""    direct = json.loads((work/'s2_direct_lib_sim.json').read_text())
    physics={}
    for file,channel in [('ice_out.json.raw.json','ice'),('gl_out.json.raw.json','glacier')]:
        data=physics_sidecar(work/file,channel)
        good=data[data[f'{channel}_match'].gt(0)]
        for q,g in good.groupby('query_id'):
            physics.setdefault(q,[]).append(set(g.smiles))
    checked={}
""",1)
runner=runner.replace("        similarity = float(direct[query_id])","""        if query_id not in direct:
            checked[query_id]={'branch':'missing'}
            return
        similarity = float(direct[query_id])""",1)
runner=runner.replace("""        if similarity >= .90:
            return""","""        if similarity >= .80:
            checked[query_id]={'branch':'shield80'}
            return
        pool=set(listing.split(';')[:25])
        if not any(len(pool & covered)>=2 for covered in physics.get(query_id,[])):
            checked[query_id]={'branch':'uncovered'}
            return""",1)
runner=runner.replace("""    if not rows:
        return""","""    if not rows:
        print(f'[p2] eligible=0 preserved={len(incoming)}',flush=True)
        return checked""",1)
runner=runner.replace("""                listing = ';'.join(predict_order(values, features.transform, models) + tail)""","""                z=residual_scores(values, features.transform, models)
                scores=1/(np.arange(len(z))+1)+.50*z
                order=np.argsort(-scores,kind='stable')
                old=values.smiles.tolist()
                listing=';'.join([old[i] for i in order]+tail)
                checked[query_id]={'branch':'covered','z':z.tolist(),'old':old}""",1)
runner=runner.replace("    os.replace(temp, work/'submission.csv')","""    os.replace(temp, work/'submission.csv')
    print(f'[p2] eligible={len(candidate_lists)} residual_applied={sum(v["branch"]=="covered" for v in checked.values())}',flush=True)
    return checked""",1)
pre=src(p,0).replace('SUBP1_PREFLIGHT_PASS','SUBP2_BASE_PINS_PASS')
s2pre=src(b,0)
additional=s2pre[s2pre.index('_pf_v3=_pf_file'):s2pre.index('elapsed=time.monotonic()-_pf_start',s2pre.index("bundle=_pf_file"))]
pre+=additional+"\nprint('SUBP2_PREFLIGHT_PASS bundle_sha256=12/12',flush=True)\n"
p['cells'][0]['source']=pre
p['cells'][53]['source']=fiora_cell
p['cells'][54]['source']="import base64 as _p2_b64,gzip as _p2_gzip\nexec(compile(_p2_gzip.decompress(_p2_b64.b64decode("+repr(packed(h1))+")).decode(),'<P2 H1N1>','exec'),{'SESSION_START':NB_T0,'RERUN':_vt_rerun})"
s2call=src(b,57)
call=s2call[s2call.index('def s2_live_apply():'):]
call=call.replace("'_sub_s2_stage2.py'","'_sub_p2_stage2.py'")
call=call.replace("    s2_live_apply()","    capture_neural()\n    s2_live_apply()")
raw="import base64 as _p2_b64,gzip as _p2_gzip\nS2_RUNNER=_p2_gzip.decompress(_p2_b64.b64decode("+repr(packed(runner))+")).decode()\nexec(compile(_p2_gzip.decompress(_p2_b64.b64decode("+repr(packed(sd))+")).decode(),'<P2 neural capture>','exec'))\n"+call
p['cells'].insert(55,cell(raw))
for key,val in [('H1',h1),('SDR',sd),('RUNNER',runner)]:
 cpu=setvar(cpu,key,val)
cpu=cpu.replace('direct[key]>=.90','direct[key]>=.80').replace('meta.direct_lib_sim.lt(.90)','meta.direct_lib_sim.lt(.80)')
cpu=cpu.replace("if positive and negative and positive[0]!=negative[0]:","if False:  # Keep the two case inputs on the verified holdout.")
cpu=cpu.replace('n1_sdr()','capture_neural()')
a=cpu.index("current=pd.read_csv(work/'submission.csv'")
bidx=cpu.index("raw_frame=pd.read_parquet",a)
cpu=cpu[:a]+"""current=pd.read_csv(work/'submission.csv',dtype=str,keep_default_na=False)
before=current.set_index('molecule_id').smiles.to_dict()
shield=current.iloc[0].copy()
shield.molecule_id='synthetic_lock'
missing=shield.copy()
missing.molecule_id='synthetic_missing'
current=pd.concat([current,pd.DataFrame([shield,missing])],ignore_index=True)
current.to_csv(work/'submission.csv',index=False)
receipt=work/'s2_direct_lib_sim.json'
gates=json.loads(receipt.read_text())
gates['synthetic_lock']=.95
receipt.write_text(json.dumps(gates))
checks=stage['run_stage2'](work,bundle,mounts,hold,NB_T0,False)
result=pd.read_csv(work/'submission.csv',dtype=str,keep_default_na=False).set_index('molecule_id')
if checks[positive[0]]['branch']!='covered' or checks[negative[0]]['branch']!='uncovered':
    raise ValueError(f'Expected covered A and uncovered B: {checks}')
if result.loc[negative[0],'smiles']!=before[negative[0]] or result.loc['synthetic_lock','smiles']!=shield.smiles or result.loc['synthetic_missing','smiles']!=missing.smiles:
    raise ValueError('P2 unexpectedly changed a protected row')
a=checks[positive[0]]
expected=sorted(range(len(a['old'])),key=lambda i:-(1/(i+1)+.50*a['z'][i]))
if ';'.join(a['old'][i] for i in expected)!=result.loc[positive[0],'smiles']:
    raise ValueError('Covered case violated incoming prior formula')
"""+cpu[bidx:]
cpu=cpu.replace("if not all(counts.values()) or time.time()-NB_T0>=1200:","if not all(counts[k] for k in ('ice_match','glacier_match','base_neural','v3','fragment_explained','loss_feasible')) or time.time()-NB_T0>=1200:")
a=cpu.index("print('SUBS2_REAL_LIVE_E2E_PASS")
cpu=cpu[:a]+"""print(f'SUBP2_3BRANCH_E2E_PASS|caseA_finite=True|caseB_uncovered_unchanged=True|caseC_shield80_unchanged=True|caseC_missing_unchanged=True|alpha=0.50|exceptions=0',flush=True)
print(f'SUBP2_WALL_SECS|{time.time()-NB_T0:.2f}',flush=True)
"""
c['cells'][0]['source']=src(c,0).replace('SUBS2_PREFLIGHT_PASS','SUBP2_PREFLIGHT_PASS')
c['cells'][1]['source']=cpu
meta=json.loads((p1/'kernel-metadata.json').read_text())
for item in ('casmi26-simnp-scorer-450k-v3','casmi26-m63-stage2-parity-export-cpu'):
 meta['kernel_sources'].append('krishnaanchal/'+item)
cm=json.loads((old/'kernel-metadata.json').read_text())
for n,m,dn,slug,is_cpu in [(p,meta,'sub_p2_0513_resid_s2','casmi26-sub-p2-0513-resid-s2',False),(c,cm,'sub_p2_exec74_cpu_e2e','casmi26-sub-p2-exec74-cpu-e2e',True)]:
 d=root/dn;d.mkdir(exist_ok=True)
 for i,cc in enumerate(n['cells']):
  cc['source']=''.join(cc['source'])
  if cc['cell_type']=='code':compile(cc['source'],f'{dn}:{i}','exec')
 raw=json.dumps(n,ensure_ascii=False,separators=(',',':')).encode()
 if len(raw)>=1000000:raise ValueError(f'{dn} too large {len(raw)}')
 (d/'notebook.ipynb').write_bytes(raw)
 m.update(id='krishnaanchal/'+slug,title=slug,enable_gpu=not is_cpu,enable_internet=False)
 (d/'kernel-metadata.json').write_text(json.dumps(m),encoding='utf8')
 print(slug,len(raw),[len(m[k+'_sources']) for k in ('competition','dataset','kernel')])
(d/'p2_live_runner.py').write_text(runner,encoding='utf8')
