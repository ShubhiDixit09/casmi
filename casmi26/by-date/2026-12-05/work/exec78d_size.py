import ast,json
from pathlib import Path
p=Path('casmi26_gold/m76_live_k0_backtest/full_draft/notebook.ipynb')
n=json.loads(p.read_text(encoding='utf8'))
print([len(c['source']) for c in n['cells']])
for i in (1,2):
 for a in ast.parse(n['cells'][i]['source']).body:
  if isinstance(a,ast.Assign) and isinstance(a.value,ast.Constant) and isinstance(a.value.value,str) and len(a.value.value)>1000:
    print(i,a.targets[0].id,len(a.value.value))
