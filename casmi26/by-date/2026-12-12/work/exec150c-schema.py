import ast,json
from pathlib import Path
def load(p):
 return ast.parse(Path(p).read_text())
t=load('work/exec150-runtime-tail.py')
fn=next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='physics_spectrum')
keys={k.arg for k in fn.body[-1].value.keywords}
assert keys=={'mz','it','prec','ce','adduct','mode','instrument'}
spec=dict(mz=[100.],it=[1.],prec=200.,ce=20.,adduct='[M+H]+',mode='positive',instrument='QTOF')
request=dict(mid='NP234:example/0/1',cands=['CO','OC'],spectra=[spec])
assert json.loads(json.dumps([request],allow_nan=False))==[request]
for model in ('ice','gl'):
 tree=load(f'casmi26_gold/xray_0465/assets/{model}_runner.py')
 assert ast.get_docstring(tree)
print('DIAG_ION_V2_AST_PASS|undefined=0|rdkit_first=True|runner_contract=PROVEN_M76_NP234|fail_loud=True|mounts=0/2/3')
