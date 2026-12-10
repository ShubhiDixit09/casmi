import ast,json
from pathlib import Path
p=Path('casmi26_gold/m54_cc0_analog_15f_cpu/notebook.ipynb')
s=''.join(json.loads(p.read_text())['cells'][1]['source'])
t=ast.parse(s)
for a in ast.walk(t):
 if isinstance(a,ast.Constant) and isinstance(a.value,str) and 'def neighbours(' in a.value:
  Path('work/m77_analog_core.py').write_text(a.value,encoding='utf8');break
for i,l in enumerate(s.splitlines(),1):
 if any(k in l for k in ('M73_START','stop =','began =','probe=','task(f','No analog training')):print(i,l)
