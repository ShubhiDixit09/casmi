import ast,json,re
from pathlib import Path
def c(p):return [''.join(x['source']) for x in json.loads(p.read_text(encoding='utf-8-sig'))['cells'] if x['cell_type']=='code']
def norm(s):
 try:return ast.dump(ast.parse(s))
 except SyntaxError:return s
for slug in ['not-not-not-m','not-not-not-motu']:
 p=next(Path('work/exec58-'+slug).glob('*.ipynb')); t=c(p)
 print(slug)
 for d in Path('casmi26_gold/audit_0520_refresh').glob('*kozykappa*'):
  x=c(next(d.glob('*.ipynb')));print(d.name,len(x),[norm(y) for y in x]==[norm(y) for y in t])
 for i in range(len(t)-4,len(t)):
  for l in t[i].splitlines():
   if len(l)<190 and re.search(r'(^\s*(?:NLC_ON|NLC_W|_cfg|_mode|_scale|OVERLAY|\w*RULE)\s*=|formula_consensus|lams=|analogs|_top25 =|ranker3.txt|lotus_refs)',l,re.I):print(i,l.strip())
