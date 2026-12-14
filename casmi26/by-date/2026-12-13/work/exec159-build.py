import ast,builtins,json,symtable
from pathlib import Path
def extract(name,src):
 return next(ast.get_source_segment(src,x) for x in ast.parse(src).body if isinstance(x,ast.FunctionDef) and x.name==name)
base=Path('casmi26_gold/sub_q6_q4_swap70')
dest=Path('casmi26_gold/sub_q8_q6_r21_reserve')
nb=json.loads((base/'notebook.ipynb').read_text(encoding='utf8'))
g=Path('work/exec157-guard-runtime.py').read_text(encoding='utf-8-sig')
choose=extract('choose',g).replace('choose(rows):','choose(rows,chem,fpnet):')
r=json.loads(Path('work/exec155b-parts.json').read_text())[2]
s=Path('work/exec159-hook.py').read_text(encoding='utf-8-sig')+'\n'+choose+'\n'+extract('rank_query',r)+'\nr21_run()\n'
t=symtable.symtable(s,'hook','exec')
known=set(dir(builtins))|{x.get_name() for x in t.get_symbols() if x.is_assigned() or x.is_imported() or x.is_namespace()}
def missing(t):return {x.get_name() for x in t.get_symbols() if x.is_referenced() and x.is_global() and x.get_name() not in known}.union(*(missing(c) for c in t.get_children()))
assert not missing(t),missing(t)
exec('import math\n'+'\n'.join(extract(x,s) for x in ('enabled','insert_r21','r21_fixture'))+'\nr21_fixture()',{})
original=list(nb['cells'])
nb['cells'].append(dict(cell_type='code',id='play2b-r21-post-hook',metadata={},execution_count=None,outputs=[],source=s.splitlines(keepends=True)))
assert nb['cells'][:-1]==original
for c in nb['cells']:
 if c['cell_type']=='code':compile(''.join(c['source']),'cell','exec')
m=json.loads((base/'kernel-metadata.json').read_text());m.update(id='krishnaanchal/casmi26-sub-q8-q6-r21-reserve',title='casmi26-sub-q8-q6-r21-reserve')
assert [len(m[k]) for k in ('competition_sources','dataset_sources','kernel_sources')]==[1,21,2] and m['enable_gpu'] and not m['enable_internet'] and m['is_private']
dest.mkdir(exist_ok=True)
(dest/'notebook.ipynb').write_text(json.dumps(nb,indent=1),encoding='utf8')
(dest/'kernel-metadata.json').write_text(json.dumps(m,indent=2),encoding='utf8')
print('SUB_Q8_AST_PASS|undefined=0|mounts_identical_to_Q6=True|r21_selftest=PASS|mounts=1/21/2')
