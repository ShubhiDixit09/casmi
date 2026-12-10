import ast,base64,gzip,json
from pathlib import Path
for label,d,i in [('p1','work/p1-quick-save-remote',54),('m1','casmi26_gold/sub_m1_v5_fiora_runtime',54)]:
 p=next(Path(d).glob('*.ipynb'))
 n=json.loads(p.read_text(encoding='utf-8-sig'))
 for a in ast.walk(ast.parse(''.join(n['cells'][i]['source']))):
  if isinstance(a,ast.Constant) and isinstance(a.value,str) and len(a.value)>1000:
   try:s=gzip.decompress(base64.b64decode(a.value)).decode()
   except Exception:continue
   if 'def overlay(' in s:Path(f'work/exec72-src/{label}_h1n1.py').write_text(s,encoding='utf8');break
