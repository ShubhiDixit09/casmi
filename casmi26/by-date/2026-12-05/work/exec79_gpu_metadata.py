import ast,hashlib,json
from pathlib import Path
d=Path('casmi26_gold/m76_live_k0_backtest')
out=d/'full_draft'
n=json.loads((out/'notebook.ipynb').read_text(encoding='utf8'))
c=''.join(n['cells'][0]['source'])
tree=ast.parse(c)
v=next(a.value.value for a in tree.body if isinstance(a,ast.Assign) and isinstance(a.targets[0],ast.Name) and a.targets[0].id=='FROZEN_B64')
assert hashlib.sha256(v.encode()).hexdigest()=='2a0cb5f621e46dd060d3035f8468166cdb4212d104abbf83d0dc7610511e83c3'
assert 'PREFLIGHT_ONLY = False' in c and n['metadata']['kernelspec']['name']=='python3'
m=json.loads((d/'kernel-metadata.json').read_text())
slug='casmi26-m76-live-k0-backtest'
m.update(id='krishnaanchal/'+slug,title=slug,is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=False,machine_shape='NvidiaTeslaT4')
assert [len(m[k+'_sources']) for k in ('competition','dataset','kernel')]==[1,16,4]
(out/'kernel-metadata.json').write_text(json.dumps(m),encoding='utf8')
print('M76_GPU_DRAFT_CONFIG_PASS')
