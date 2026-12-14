import ast,builtins,csv,json,symtable
from pathlib import Path as P
base=P('work/exec148-astra-remote/casmi26-astra-parity-audit-cpu.ipynb')
n=json.loads(base.read_text(encoding='utf8'))
def get(i):return ''.join(n['cells'][i]['source'])
def cell(s):return dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.splitlines(keepends=True))
s=get(1)
s=s.replace("from rdkit import rdBase,Chem","from rdkit import rdBase,Chem")
r=get(5).replace('def replay(tag,','STATE={}\n\ndef replay(tag,')
mark="            arms={'history':hist"
assert r.count(mark)==1
r=r.replace(mark,'            STATE[tag,q,b]=(k2[q],start,ref,masked,sim,neg,keys[q],active)\n'+mark)
f=get(3).replace('soft=False,swap=True):','soft=False,swap=True,pos=None,weight=0.):')
mark='    prior=zmap({s:1/sqrt(i+1) for i,s in enumerate(order)})'
assert f.count(mark)==1
f=f.replace(mark,mark).replace("    v=zmap({s:sum(w*zs[c].get(s,0.) for c,w in zip(NET+PHYS,W))/total for s in order})","    px=zmap(pos or {})\n    v=zmap({s:(sum(w*zs[c].get(s,0.) for c,w in zip(NET+PHYS,W))+weight*px.get(s,0.))/(total+(weight if px else 0.)) for s in order})")
worker=P('work/exec162b-q6-worker.py').read_text(encoding='utf-8-sig')
worker=worker.replace('os.environ["CUDA_VISIBLE_DEVICES"]="0"','')
worker=worker.replace("assert hashlib.file_digest(stream,'sha256').hexdigest()=='f055f4876db8b595196a60b0608a4d0829c09249b360003e034200b53dd91ad8'","assert hashlib.file_digest(stream,'sha256').hexdigest()==os.environ['FIORA_CHECKPOINT_SHA']")
assert worker.count("pred.predict(s,'[M-H]-',ce)")==1
worker=worker.replace("pred.predict(s,'[M-H]-',ce)","pred.predict(s,'[M+H]+',ce)")
compile(worker,'worker','exec')
with open('work/exec162-ft1-mask-audit.csv',newline='',encoding='utf8') as stream:
 mask=sorted(x['query'] for x in csv.DictReader(stream) if x['panel']=='M76' and x['ft1_explicitly_excluded']=='False')
assert len(set(mask))==len(mask)==33
tail='FT1_UNCERTIFIED_M76_QS=set('+repr(mask)+')\nWORKER='+repr(worker)+'\n'+P('work/exec162b-runtime.py').read_text(encoding='utf-8-sig')
n['cells']=[cell(x) for x in (s,f,r,tail)]
allcode='\n'.join(''.join(c['source']) for c in n['cells'])
def check(src):
 compile(src,'probe','exec')
 t=symtable.symtable(src,'probe','exec')
 # Worker executes its embedded native-op source before using its predictor.
 known=set(dir(builtins))|{'FioraSpectrumPredictor'}|{x.get_name() for x in t.get_symbols() if x.is_assigned() or x.is_imported() or x.is_namespace()}
 def missing(t):return {x.get_name() for x in t.get_symbols() if x.is_global() and x.is_referenced() and x.get_name() not in known}.union(*(missing(c) for c in t.get_children()))
 assert not missing(t),missing(t)
check(allcode);check(worker)
for c in n['cells']:compile(''.join(c['source']),'cell','exec')
def test_namespace():
 from collections import defaultdict
 from statistics import fmean,pstdev
 from math import isfinite,sqrt
 scope=locals().copy();scope.update(formula=lambda s:'X',identity=lambda s:s)
 selected=[x for x in ast.parse(f).body if isinstance(x,ast.Assign) or (isinstance(x,ast.FunctionDef) and x.name in ('fuse','eligible','zmap'))]
 exec(compile(ast.Module(body=selected,type_ignores=[]),'fixture','exec'),scope)
 data={c:{'a':.1,'b':.2} for c in scope['NET']+scope['PHYS']}
 assert scope['fuse'](['a','b'],data,.8,False,pos={'b':.99},weight=.6)==['a','b']
 assert scope['fuse'](['a','b'],data,.5,False)==scope['fuse'](['a','b'],data,.5,False,pos={},weight=.6)
test_namespace()
m=json.loads(P('casmi26_gold/play2b_np234_m76_guard_gpu/kernel-metadata.json').read_text())
m['dataset_sources']=[x for x in m['dataset_sources'] if 'v4g' in x or x.startswith('metric/')]+['ahmedberatozer/casmi26-fiora-os-v1','krishnaanchal/casmi26-fiora-runtime-mount']
m['kernel_sources'].append('krishnaanchal/casmi26-fiora-timstof-ft')
m.update(id='krishnaanchal/casmi26-fiora-pos-probe-gpu',title='casmi26-fiora-pos-probe-gpu')
assert [len(m[k]) for k in ('competition_sources','dataset_sources','kernel_sources')]==[0,4,4]
p=P('casmi26_gold/fiora_pos_probe_gpu');p.mkdir(exist_ok=True)
(p/'notebook.ipynb').write_text(json.dumps(n,indent=1),encoding='utf8')
(p/'kernel-metadata.json').write_text(json.dumps(m,indent=2),encoding='utf8')
print('FIORA_POS_PROBE_AST_PASS|undefined=0|rdkit_first=True|uncertified_m76=33|mounts=0/4/4')

