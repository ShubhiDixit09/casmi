import ast,base64,gzip,json
from pathlib import Path
n=json.loads(Path('casmi26_gold/sub_k0_base0512/notebook.ipynb').read_text(encoding='utf8'))
for i,c in enumerate(n['cells']):
 if c['cell_type']!='code':continue
 s=''.join(c['source'])
 for a in ast.walk(ast.parse(s)):
  if isinstance(a,ast.Assign) and isinstance(a.targets[0],ast.Name) and a.targets[0].id=='_VT_FILES':
   d=ast.literal_eval(a.value)
   for name,x in d.items():
    b=base64.b64decode(x)
    if b'/kaggle/input' in b:print('VT nested',i,name,b.count(b'/kaggle/input'))
