import ast
import json
import symtable
from pathlib import Path
g=Path('casmi26_gold')
src=g/'sub_q8_q6_r21_reserve'
dst=g/'sub_q9_q8_gnps_r1strict'
def load(path):
    return json.loads(path.read_text(encoding='utf-8'))
nb=load(src/'notebook.ipynb')
old=list(nb['cells'])
bench='\n'.join(''.join(c['source']) for c in load(g/'extlib_ms2_bench_cpu/notebook.ipynb')['cells'])
q8=''.join(old[-1]['source'])
def take(s,names):
    return '\n\n'.join(ast.get_source_segment(s,n) for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name in names)
hook=Path('work/exec166-hook.py').read_text(encoding='utf-8').replace('# COPIED_HELPERS',take(bench,{'cosine','peakset','pol','vector','number'})+'\n\n'+take(q8,{'enabled'}))
pure={'cosine','enabled','promote','q9_fixture'}
fixture=ast.Module(body=[n for n in ast.parse(hook).body if isinstance(n,ast.FunctionDef) and n.name in pure],type_ignores=[])
scope={'math':__import__('math')}
exec(compile(fixture,'<fixture>','exec'),scope)
scope['q9_fixture']()
symtable.symtable(hook,'Cell 34','exec')
nb['cells'].append(dict(cell_type='code',id='gnps-r1strict',metadata={},execution_count=None,outputs=[],source=hook.splitlines(True)))
assert nb['cells'][:-1]==old
for i,c in enumerate(nb['cells']):
    if c['cell_type']=='code': compile(''.join(c['source']),f'cell{i+1}','exec')
m=load(src/'kernel-metadata.json')
assert [len(m[k]) for k in ('competition_sources','dataset_sources','kernel_sources')]==[1,21,2]
assert m['enable_gpu'] and m['is_private'] and not m['enable_internet']
m.update(id='krishnaanchal/casmi26-sub-q9-q8-gnps-r1strict',title='casmi26-sub-q9-q8-gnps-r1strict')
m['dataset_sources'].append('aryanawasthiteykik/casmi26-gnps-community-cc0')
dst.mkdir(exist_ok=True)
(dst/'notebook.ipynb').write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
(dst/'kernel-metadata.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8')
Path('work/exec166-check.py').write_text(hook,encoding='utf-8')
