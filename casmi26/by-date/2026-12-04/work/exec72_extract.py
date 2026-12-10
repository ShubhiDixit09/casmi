import ast,base64,gzip,json,re
from pathlib import Path
roots={'n1':'casmi26_gold/sub_n1_0512_clean_stack','s2':'work/exec72-s2','m1':'casmi26_gold/sub_m1_v5_fiora_runtime','k2':'casmi26_gold/sub_k2_0512_fioraneg','team':'work/exec72-0521'}
out=Path('work/exec72-src');out.mkdir(exist_ok=True)
for k,d in roots.items():
 p=next(Path(d).glob('*.ipynb'),None)
 if not p:continue
 n=json.loads(p.read_text(encoding='utf-8-sig'))
 print(k, len(n['cells']))
 for i,c in enumerate(n['cells']):
  if c['cell_type']!='code':continue
  s=''.join(c['source'])
  if k in ('n1','s2','m1','k2') and i<44:continue
  (out/f'{k}_{i}.py').write_text(s,encoding='utf8')
  try:t=ast.parse(s)
  except SyntaxError:continue
  for a in ast.walk(t):
   if not isinstance(a,ast.Constant) or not isinstance(a.value,str) or len(a.value)<1000:continue
   v=a.value
   try:v=gzip.decompress(base64.b64decode(v)).decode()
   except Exception:pass
   if '\n' in v and any(x in v for x in ('def ', 'FROZEN_B64')):
    (out/f'{k}_{i}_{a.lineno}.py').write_text(v,encoding='utf8')
