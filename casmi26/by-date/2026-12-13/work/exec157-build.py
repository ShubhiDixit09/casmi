import ast,builtins,json,symtable,hashlib
from pathlib import Path as P
n,pre,orig,scorer=json.loads(P('work/exec155b-parts.json').read_text())
a=json.loads(P('work/exec148-astra-remote/casmi26-astra-parity-audit-cpu.ipynb').read_text(encoding='utf8'))
def source(i):return ''.join(a['cells'][i]['source'])
setup=source(1)
pre=pre.replace('10800','5400').replace('PLAY2B 3-hour','GUARD 90-minute').replace("print('PLAY2B_PINS_PASS|checkpoints=5',flush=True)","")
setup=setup[setup.index("path=one('gl_fuse.py'"):]
pre+="\nimport json\n"+source(1)[source(1).index('def one('):source(1).index('abi=')]+ "\n"+source(1)[source(1).index('from functools import lru_cache'):source(1).index('def one(')]+'\nfrom rdkit import Chem\nfrom rdkit.Chem import rdMolDescriptors\nfrom rdkit.Chem.MolStandardize import rdMolStandardize\n'+setup
replay=source(5).replace("def replay(tag,", "STATE={}\n\ndef replay(tag,")
mark="            arms={'history':hist"
assert replay.count(mark)==1
replay=replay.replace(mark,"            STATE[tag,q,b]=(start,ref,masked,sim,neg,keys[q],active)\n"+mark)
scorer=scorer.replace('if len(candidates)>=2','if len(candidates)>=1')
fuse=source(3).replace('soft=False,swap=True):','soft=False,swap=True,extra=()):').replace('1/sqrt(i+1) for i,s','1/sqrt(26 if s in extra else i+1) for i,s')
def fn(src,name):
 t=ast.parse(src)
 return next(ast.get_source_segment(src,x) for x in t.body if isinstance(x,ast.FunctionDef) and x.name==name)
foldhash=hashlib.sha256(P('casmi26_gold/xray_0465/assets/fpnet_fold0.pt').read_bytes()).hexdigest()
tail=P('work/exec157-guard-runtime.py').read_text(encoding='utf-8-sig').replace('__FOLD_SHA__',foldhash)
def cell(s):return dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.splitlines(keepends=True))
n['cells']=[cell(x) for x in (pre,scorer,fuse,replay,fn(orig,'rank_query'),tail)]
code='\n'.join(''.join(c['source']) for c in n['cells'])
for c in n['cells']:compile(''.join(c['source']),'cell','exec')
t=symtable.symtable(code,'guard','exec')
known=set(dir(builtins))|{x.get_name() for x in t.get_symbols() if x.is_assigned() or x.is_namespace() or x.is_imported()}
def missing(t):return {x.get_name() for x in t.get_symbols() if x.is_global() and x.is_referenced() and x.get_name() not in known}.union(*(missing(c) for c in t.get_children()))
assert not missing(t),missing(t)
scope={}
exec(fn(tail,'lock_heads'),scope)
for k in (1,2):
 base=list('abc'); assert scope['lock_heads'](list('cba'),base,k)[:k]==base[:k]
m=json.loads(P('casmi26_gold/play2b_reserve_q6_gpu/kernel-metadata.json').read_text())
m.update(id='krishnaanchal/casmi26-play2b-np234-m76-guard-gpu',title='casmi26-play2b-np234-m76-guard-gpu',competition_sources=[],kernel_sources=['krishnaanchal/'+x for x in ('casmi26-m76-live-k0-150-v3','casmi26-m76-q2-clean-ablation-gpu','casmi26-np234-timstof-cache-gpu')])
assert [len(m[k]) for k in ('competition_sources','dataset_sources','kernel_sources')]==[0,7,3]
d=P('casmi26_gold/play2b_np234_m76_guard_gpu');d.mkdir(exist_ok=True)
(d/'notebook.ipynb').write_text(json.dumps(n,indent=1),encoding='utf8')
(d/'kernel-metadata.json').write_text(json.dumps(m,indent=2),encoding='utf8')
print('PLAY2B_GUARD_AST_PASS|undefined=0|rdkit_first=True|lock_selftest=PASS|mounts=0/7/3')

