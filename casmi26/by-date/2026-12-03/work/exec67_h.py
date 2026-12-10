import ast,json,base64,gzip
from pathlib import Path
n=json.loads(Path('casmi26_gold/sub_s2_0512_stage2_reranker/notebook.ipynb').read_text(encoding='utf8'))
s=''.join(n['cells'][55]['source'])
Path('work/exec67_h_cell.py').write_text(s)
for a in ast.walk(ast.parse(s)):
 if isinstance(a,ast.Constant) and isinstance(a.value,str) and len(a.value)>1000:
  try:
   v=gzip.decompress(base64.b64decode(a.value)).decode()
  except Exception: continue
  Path('work/exec67_h_worker.py').write_text(v)

