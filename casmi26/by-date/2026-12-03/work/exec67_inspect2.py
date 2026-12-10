import ast,json,base64,gzip
from pathlib import Path
n=json.loads(Path('casmi26_gold/sub_s2_0512_stage2_reranker/notebook.ipynb').read_text())
for i,c in enumerate(n['cells']):
 if c['cell_type']!='code':continue
 s=''.join(c['source'])
 if 'fiora-neg' not in s and 'VT_RUNNER_PY' not in s:continue
 print(i,len(s))
 for t in ast.walk(ast.parse(s)):
  if isinstance(t,ast.Constant) and isinstance(t.value,str) and len(t.value)>1500:
   v=t.value
   try:v=gzip.decompress(base64.b64decode(v)).decode()
   except Exception:pass
   if 'fiora-neg' in v or 'FioraSpectrumPredictor' in v:
    p=Path(f'work/exec67_n1_{i}_{t.lineno}.txt');p.write_text(v,encoding='utf8');print(p,len(v))
