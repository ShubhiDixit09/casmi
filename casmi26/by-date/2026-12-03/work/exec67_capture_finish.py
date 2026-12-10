import ast, base64, json
from pathlib import Path
d=Path('casmi26_gold/sub_s2_0512_stage2_reranker')
p=d/'notebook.ipynb'
n=json.loads(p.read_text(encoding='utf8'))
s=''.join(n['cells'][53]['source'])
a=next(t.value for t in ast.parse(s).body if isinstance(t,ast.Assign) and isinstance(t.targets[0],ast.Name) and t.targets[0].id=='_VT_FILES')
files=ast.literal_eval(a)
key='_fiora_neg_driver.py'
driver=base64.b64decode(files[key]).decode()
point="    scores=result['scores']"
raw="""    raw = result.get('raw_scores', {})
    if raw.keys() & pos:
        raise ValueError('FIORA raw capture contains positive query IDs')
    path = Path('/kaggle/working') / f's2_fiora_raw_{phase}.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(raw, allow_nan=False))
    os.replace(temp, path)
"""
if driver.count(point)!=1: raise ValueError('driver layout')
driver=driver.replace(point,raw+point)
compile(driver,key,'exec')
files[key]=base64.b64encode(driver.encode()).decode()
old=ast.get_source_segment(s,a)
s=s.replace(old,repr(files),1)
compile(s,'<VT>', 'exec')
n['cells'][53]['source']=s.splitlines(keepends=True)
p.write_text(json.dumps(n,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
f=next(Path('work/exec67-fork3').glob('*.ipynb'))
blocks={}
for cell in json.loads(f.read_text(encoding='utf-8-sig'))['cells']:
    if cell['cell_type']!='code':continue
    src=''.join(cell['source'])
    for t in ast.parse(src).body:
        if isinstance(t,ast.FunctionDef) and (t.name.startswith('ps_') or t.name in ('build_parent_lookup','parent_features')):
            blocks[t.name]=ast.get_source_segment(src,t)
b=blocks['build_parent_lookup'].replace('lookup, vm, hold','lookup, vm, hold, VTPID, POOL, TRAIN')
blocks['build_parent_lookup']=b
code='import numpy as np\n\n'+'\n\n'.join(blocks.values())+'\n'
compile(code,'<parent consensus>','exec')
(d/'stage2_parent_consensus.py').write_text(code,encoding='utf8')
print('FIORA_SIDECAR_AND_PARENT_COMPILE_PASS', list(blocks))
