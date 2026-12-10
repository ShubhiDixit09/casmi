import ast,base64,hashlib
from pathlib import Path
for name in ('n1_53','k2_52'):
 p=Path(f'work/exec72-src/{name}.py')
 s=p.read_text(encoding='utf8')
 for a in ast.walk(ast.parse(s)):
  if isinstance(a,ast.Constant) and isinstance(a.value,str) and 'pred=FioraSpectrumPredictor' in a.value:
   Path(f'work/exec72-src/{name}-worker.py').write_text(a.value,encoding='utf8')
   print(name,'worker',a.lineno,hashlib.sha256(a.value.encode()).hexdigest())
  if isinstance(a,ast.Dict):
   try:d=ast.literal_eval(a)
   except Exception:continue
   if '_fiora_neg_driver.py' in d:
    v=base64.b64decode(d['_fiora_neg_driver.py'])
    Path(f'work/exec72-src/{name}-driver.py').write_bytes(v)
    print(name,'driver',a.lineno,hashlib.sha256(v).hexdigest())

