import ast,base64,gzip,hashlib,json
from pathlib import Path
g=Path('casmi26_gold')
out=g/'m76_live_k0_backtest'
out.mkdir(exist_ok=True)
paths={
 'K0':('sub_k0_base0512',None),
 'K2':('sub_k2_0512_fioraneg',[52]),
 'M1':('sub_m1_v5_fiora_runtime',[53,54]),
 'N1':('sub_n1_0512_clean_stack',[53,54,55,56]),
 'S2':('sub_s2_0512_stage2_reranker',[53,54,55,56,57]),
 'P1':('sub_p1_0513_pinned_h1n1',[53,54]),
 'P2':('sub_p2_0513_resid_s2',[53,54,55]),
}
pin='2a0cb5f621e46dd060d3035f8468166cdb4212d104abbf83d0dc7610511e83c3'
manifest={'k0_frozen_sha256':pin,'arms':{}}
for arm,(folder,ids) in paths.items():
 path=g/folder/'notebook.ipynb'
 raw=path.read_bytes()
 nb=json.loads(raw)
 if ids is None:
  ids=[i for i,c in enumerate(nb['cells']) if c['cell_type']=='code' and '# ===== VIRTUAL NATURAL-PRODUCT TIER' in ''.join(c['source'])]
  for c in nb['cells']:
   if c['cell_type']=='code':
    for node in ast.parse(''.join(c['source'])).body:
     if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='FROZEN_B64':
      assert hashlib.sha256(ast.literal_eval(node.value).encode()).hexdigest()==pin
 if not ids:raise ValueError(f'No cells for {arm}')
 cells=[]
 for i in ids:
  source=''.join(nb['cells'][i]['source'])
  compile(source,f'{arm}/{i}','exec')
  cells.append(dict(index=i,sha256=hashlib.sha256(source.encode()).hexdigest(),source=source))
 manifest['arms'][arm]=dict(notebook=folder+'/notebook.ipynb',sha256=hashlib.sha256(raw).hexdigest(),cells=cells)
(out/'arm_sources.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
print({arm:[c['index'] for c in meta['cells']] for arm,meta in manifest['arms'].items()})
