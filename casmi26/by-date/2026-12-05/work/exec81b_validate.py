import ast,base64,gzip,hashlib,json
from pathlib import Path
n=json.loads(Path('casmi26_gold/m76_micro_probe_gpu/notebook.ipynb').read_text(encoding='utf8'))
tree=ast.parse(n['cells'][2]['source'])
steps=json.loads(gzip.decompress(base64.b64decode(ast.literal_eval(tree.body[0].value))))
s=dict(steps)[11]
scope={'FROZEN_B64':''}
exec(compile(s,'<declarations>','exec'),scope)
for f in ('patch_payloads',):
 node=next(a for a in tree.body if isinstance(a,ast.FunctionDef) and a.name==f)
 env=dict(hashlib=hashlib, json=json, base64=base64, frozen={'cells':[]}, redirect_text=lambda t,n:t)
 exec(compile(ast.Module(body=[node],type_ignores=[]),'<patch>','exec'),env)
 env[f](scope)
r=scope['MODULES']['runner.py']
assert r.count('M76_PROBE|cell=')==2
print('PROBE_INNER_TRACE_COMPILE_PASS')

