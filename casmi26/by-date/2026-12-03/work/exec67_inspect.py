import ast,json
from pathlib import Path
p=next(Path('work/exec67-fork3').glob('*.ipynb'))
n=json.loads(p.read_text(encoding='utf-8-sig'))
for c in n['cells']:
 if c['cell_type']!='code':continue
 s=''.join(c['source'])
 t=ast.parse(s)
 for x in t.body:
  if isinstance(x,ast.FunctionDef) and any(k in x.name for k in ('parent','physics','pair_score','producer','consensus')):
   Path('work/exec67_'+x.name+'.py').write_text(ast.get_source_segment(s,x),encoding='utf8')
  if isinstance(x,ast.Assign) and isinstance(x.targets[0],ast.Name) and x.targets[0].id in ('PAIR_SOURCE','FIORA_WORKER'):
   Path('work/exec67_'+x.targets[0].id+'.py').write_text(ast.literal_eval(x.value),encoding='utf8')
