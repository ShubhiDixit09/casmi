import ast,gzip,base64,json
from pathlib import Path
p=Path('casmi26_gold/sub_m1_v5_fiora_runtime/notebook.ipynb')
n=json.loads(p.read_text(encoding='utf-8-sig'))
for x in ast.walk(ast.parse(''.join(n['cells'][54]['source']))):
 if isinstance(x,ast.Constant) and isinstance(x.value,str) and len(x.value)>500:
  try:
   s=gzip.decompress(base64.b64decode(x.value)).decode()
  except Exception: continue
  Path('work/exec61_m1_worker.py').write_text(s,encoding='utf8')
  print('\n'.join(l for l in s.splitlines() if any(t in l for t in ['0.25','0.20','0.80','dual','negative','def ']))[:3200])
