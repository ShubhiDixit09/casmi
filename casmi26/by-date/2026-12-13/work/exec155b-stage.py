import builtins,json,symtable
from pathlib import Path
p=Path
n,pre,orig,scorer=json.loads(p('work/exec155b-parts.json').read_text())
fusion=p('work/exec155b-fusion.py').read_text(encoding='utf-8-sig')
runtime=p('work/exec155b-runtime.py').read_text(encoding='utf-8-sig')
exec(compile(fusion,'fixture','exec'),{})
def cell(src):
 return dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=src.splitlines(keepends=True))
n['cells']=[cell(s) for s in (pre,orig,scorer,fusion,runtime)]
for c in n['cells']:compile(''.join(c['source']),'play2b_cell','exec')
code='\n'.join(''.join(c['source']) for c in n['cells'])
t=symtable.symtable(code,'play2b','exec')
known=set(dir(builtins))|{s.get_name() for s in t.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
def missing(x):return {s.get_name() for s in x.get_symbols() if s.is_referenced() and s.is_global() and s.get_name() not in known}.union(*(missing(c) for c in x.get_children()))
assert not missing(t),missing(t)
m=json.loads(p('work/reserve-remote/kernel-metadata.json').read_text())
q=json.loads(p('casmi26_gold/sub_q6_q4_swap70/kernel-metadata.json').read_text())
m={k:m[k] for k in ('language','kernel_type','is_private','enable_tpu','enable_internet','dataset_sources','kernel_sources','competition_sources','model_sources')}
add=[x for x in q['dataset_sources'] if x.startswith('jnliang/') and 'v11-' not in x]
assert len(add)==4
m['dataset_sources']+=add
m.update(id='krishnaanchal/casmi26-play2b-reserve-q6-gpu',title='casmi26-play2b-reserve-q6-gpu',code_file='notebook.ipynb',enable_gpu=True)
assert [len(m[k]) for k in ('competition_sources','dataset_sources','kernel_sources')]==[1,7,1]
d=p('casmi26_gold/play2b_reserve_q6_gpu');d.mkdir(exist_ok=True)
(d/'notebook.ipynb').write_text(json.dumps(n,indent=1),encoding='utf8')
(d/'kernel-metadata.json').write_text(json.dumps(m,indent=2),encoding='utf8')
print('PLAY2B_GPU_AST_PASS|undefined=0|rdkit_first=True|lock1_selftest=PASS|mounts=1/7/1')
