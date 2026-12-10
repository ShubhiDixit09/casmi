import ast,json
from pathlib import Path
d=Path('casmi26_gold/m57_facs_vs_sdr_cpu_cv')
base=json.loads(Path('casmi26_gold/m54_formula_clean_v4/notebook.ipynb').read_text(encoding='utf-8-sig'))
wanted={'HOLDOUT','COHORT_KEYS','NP_KEYS'}
keys={t.targets[0].id:ast.literal_eval(t.value) for t in ast.parse(base['cells'][1]['source']).body if isinstance(t,ast.Assign) and isinstance(t.targets[0],ast.Name) and t.targets[0].id in wanted}
if {k:len(v) for k,v in keys.items()}!={'HOLDOUT':750,'COHORT_KEYS':338,'NP_KEYS':238}:raise ValueError('Cohort mismatch')
def cell(s):
    tree=ast.parse(s)
    if any(isinstance(n,ast.Assert) for n in ast.walk(tree)):raise ValueError('Bare assert')
    return dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s)
cells=[cell((d/'preflight.py').read_text(encoding='utf-8-sig')),cell('\n'.join(f'{k}={v!r}' for k,v in keys.items())+'\n'+(d/'benchmark.py').read_text(encoding='utf-8-sig'))]
base['cells']=cells
(d/'notebook.ipynb').write_text(json.dumps(base,indent=1))
print('M57 notebook syntax and exact cohort constants PASS')
