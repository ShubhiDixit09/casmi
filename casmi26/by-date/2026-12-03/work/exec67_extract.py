import ast,json,base64
from pathlib import Path
n=json.loads(Path('casmi26_gold/sub_s2_0512_stage2_reranker/notebook.ipynb').read_text())
s=''.join(n['cells'][53]['source'])
for node in ast.walk(ast.parse(s)):
 if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='_VT_FILES':
    for k,v in ast.literal_eval(node.value).items():
        Path(f'work/exec67_{k}').write_bytes(base64.b64decode(v))
 if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='write_text' and node.args and isinstance(node.args[0],ast.Constant):
    v=node.args[0].value
    if isinstance(v,str) and len(v)>1000:
        p=Path(f'work/exec67_s2_literal_{node.lineno}.py');p.write_text(v,encoding='utf8')
