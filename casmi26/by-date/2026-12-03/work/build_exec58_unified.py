import ast
import json
from pathlib import Path

root=Path('casmi26_gold')
d=root/'unified_cv_evaluator'
base=json.loads((root/'m54_formula_clean_v4/notebook.ipynb').read_text(encoding='utf-8-sig'))
source=base['cells'][1]['source']
nodes=ast.parse(source).body
cutoff=next(x.lineno for x in nodes if isinstance(x,ast.FunctionDef) and x.name=='formula_cv')
helpers='\n'.join(source.splitlines()[:cutoff-1])+'\n'
cohorts={}
for x in nodes:
    if isinstance(x,ast.Assign) and isinstance(x.targets[0],ast.Name) and x.targets[0].id in {'COHORT_KEYS','HOLDOUT','NP_KEYS'}:
        cohorts[x.targets[0].id]=ast.literal_eval(x.value)
fn=(root/'m57_facs_vs_sdr_cpu_cv/benchmark.py').read_text(encoding='utf-8-sig')
tail='\n'.join(fn.splitlines()[:next(x.lineno for x in ast.parse(fn).body if isinstance(x,ast.FunctionDef) and x.name=='assess')-1])
evaluator=(d/'evaluator.py').read_text(encoding='utf-8-sig')
replay=(d/'replay.py').read_text(encoding='utf-8-sig')
def cell(s):
    compile(s,'<unified-cv>','exec')
    if any(isinstance(x,ast.Assert) for x in ast.walk(ast.parse(s))):raise ValueError('Bare assertion')
    return dict(cell_type='code',metadata={},source=s,outputs=[],execution_count=None)
base['cells']=[cell(evaluator+'\n'+'\n'.join(f'{k}={v!r}' for k,v in cohorts.items())),cell(helpers+tail+'\n'+replay),cell('main()\n')]
base['metadata']['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'}
(d/'notebook.ipynb').write_text(json.dumps(base,indent=1),encoding='utf8')
(d/'kernel-metadata.json').write_text(json.dumps(dict(id='krishnaanchal/casmi26-unified-cv-evaluator',title='CASMI26 Unified CV Evaluator',code_file='notebook.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_internet=False,competition_sources=[],dataset_sources=['metric/rdkit-2026-3-3-wheel'],kernel_sources=[]),indent=2),encoding='utf8')
ns={}
exec(base['cells'][0]['source'],ns)
f=ns['validate'](Path('work/exec58-smoke/m47_candidates.parquet'),fixture=True)
a=ns['ARMS'][0]
rows={}
for q,g in f.groupby('query_id'):
    ordered=g.sort_values('base_rank').key.tolist()
    shuffled=g.sort_values('blind_base_neural',ascending=False).key.tolist()
    rows[q]={'truth':g.truth.iloc[0],'orders':{a:{'real':ordered,'blind':shuffled}}}
txt=ns['evaluate'](rows,{'SMOKE':list(rows)},{a:'35-row actual smoke reference'})
if 'SMOKE' not in txt or txt.count('CV PENDING')!=10:
    raise ValueError('Fixture expected one baseline row and ten unverified pending arms')
print('UNIFIED_CV_FIXTURE_PASS rows=35 queries=3 kernelspec=python3 syntax=PASS ledger_emitter=PASS')
