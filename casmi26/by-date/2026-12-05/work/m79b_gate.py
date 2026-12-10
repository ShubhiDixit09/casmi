import json
from pathlib import Path
d=Path('casmi26_gold/m76_live_k0_backtest')
old="passed = mrr['S2'] < mrr['N1'] < mrr['K0'] <= mrr['M1']"
new="passed = mrr['S2'] < mrr['N1'] and mrr['P1'] < mrr['K0'] <= mrr['M1']"
p=d/'scorecard.py'
s=p.read_text(encoding='utf-8-sig')
assert s.count(old)==1
p.write_text(s.replace(old,new),encoding='utf8')
p=d/'full_draft/notebook.ipynb'
n=json.loads(p.read_text(encoding='utf8'))
for c in n['cells']:
 s=''.join(c['source']).replace(old,new)
 compile(s,'M76 draft','exec')
 c['source']=s
assert any(new in c['source'] and 'Cond_MRR25' in c['source'] and 'Recall25' in c['source'] for c in n['cells'])
p.write_text(json.dumps(n,ensure_ascii=False,separators=(',',':')),encoding='utf8')
