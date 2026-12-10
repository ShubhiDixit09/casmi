import ast,hashlib,json
from pathlib import Path
d=Path('casmi26_gold/sub_s2_0512_stage2_reranker')
n=json.loads((d/'notebook.ipynb').read_text(encoding='utf8'))
m=json.loads((d/'kernel-metadata.json').read_text())
for c in n['cells']:
 if c['cell_type']!='code':continue
 src=''.join(c['source'])
 compile(src,'<cell>','exec')
 for node in ast.parse(src).body:
  if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FROZEN_B64' for t in node.targets):
   print('FROZEN_B64',hashlib.sha256(ast.literal_eval(node.value).encode()).hexdigest())
print(n['metadata']['kernelspec'],[len(m[k+'_sources']) for k in ('competition','dataset','kernel')])
