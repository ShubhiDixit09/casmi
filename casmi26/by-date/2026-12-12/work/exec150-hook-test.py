import ast,json,tempfile
from pathlib import Path
n=json.loads(Path('casmi26_gold/diag_ion_top2_gpu/notebook.ipynb').read_text(encoding='utf8'))
t=ast.parse(''.join(n['cells'][-1]['source']))
scope={'ast':ast}
exec(compile(ast.Module(body=[x for x in t.body if isinstance(x,ast.FunctionDef) and x.name in ('patch_runner','_q3_sparse_runner')],type_ignores=[]),'fixture','exec'),scope)
with tempfile.TemporaryDirectory() as temp:
 for name in ('ice_runner.py','gl_runner.py'):
    out=Path(temp)/name
    scope['patch_runner'](Path('casmi26_gold/xray_0465/assets')/name,out,Path(temp)/'capture.jsonl')
    s=out.read_text()
    assert 'ceb, strong, precursor) in enumerate(plan)' in s
    assert 'strong,float(sp[' in s
print('DIAG_RUNNER_HOOK_FIXTURE_PASS|runners=2')

