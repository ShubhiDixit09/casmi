import json,hashlib
from pathlib import Path
a=Path('casmi26_gold/m76_live_k0_backtest/full_draft/notebook.ipynb')
b=next(Path('work/m76-gpu-v2-remote').glob('*.ipynb'))
def src(p):return [''.join(c['source']) for c in json.loads(p.read_text(encoding='utf-8-sig'))['cells'] if c['cell_type']=='code']
x,y=src(a),src(b)
assert x==y
s='\n'.join(y)
for needle in ('signal.alarm(18000)','M76_PANEL_SPEC','M76_STAGE|cell=','M76_BATCH_RULE_AUDIT','P1_zprior','P2_zprior_resid','M76_REGIME_MISMATCH'):
 assert needle in s,needle
print('REMOTE_SOURCE_MATCH',len(y),hashlib.sha256(s.encode()).hexdigest())
