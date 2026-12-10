import ast
import json
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
p = Path('casmi26_gold/train_frnet_v2/notebook.ipynb')
tree = ast.parse(json.loads(p.read_text(encoding='utf-8'))['cells'][0]['source'])
nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('write_shard','read_shard')]
with TemporaryDirectory(dir='work') as tmp:
    scope = {'np':np,'rss_mb':lambda:0,'SHARDS':Path(tmp)}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'shard-check', 'exec'),scope)
    f0 = {'edge': np.zeros((0,2), dtype=np.int64), 'node_x':np.arange(6,dtype=np.float32).reshape(3,2)}
    f1 = {'edge': np.array([[1,0]],dtype=np.int64), 'node_x':np.arange(4,dtype=np.float32).reshape(2,2)}
    path,count = scope['write_shard']([('a',None,[f0,f1]),('b',None,[f1])],0)
    group = scope['read_shard'](path)
    assert count == 2 and [len(g[2]) for g in group] == [2,1]
    assert all(np.array_equal(group[0][2][i][k],f[k]) for i,f in enumerate((f0,f1)) for k in f)
print('Trainer compact shard round trip passed')
