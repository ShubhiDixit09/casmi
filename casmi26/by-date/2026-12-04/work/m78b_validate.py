import ast,sys,json
from pathlib import Path
sys.path.insert(0,'casmi26_gold/m76_live_k0_backtest')
from shadow_input import redirect_frozen, redirect_text, ORIGINAL
p=Path('casmi26_gold/sub_k0_base0512/notebook.ipynb')
n=json.loads(p.read_text(encoding='utf-8-sig'))
payload=None
for c in n['cells']:
 if c['cell_type']!='code':continue
 for a in ast.parse(''.join(c['source'])).body:
  if isinstance(a,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FROZEN_B64' for t in a.targets):
   payload=ast.literal_eval(a.value)
   break
 if payload is not None:break
if payload is None:raise ValueError('No frozen payload')
frozen=redirect_frozen(payload)
vt=redirect_text(Path('casmi26_gold/xray_0465/vt_runner.py').read_text(encoding='utf8'),'<VT>')
print('M76_LOCAL_REDIRECT_COMPILE_PASS',len(frozen['cells']),vt.count(ORIGINAL))
