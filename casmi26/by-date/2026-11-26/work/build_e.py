import ast, json
from pathlib import Path
p = Path('casmi26_gold')
src = p/'sub_c2_vt_frnet'
dst = p/'sub_e_frnet2x'
n = json.loads((src/'notebook.ipynb').read_text(encoding='utf-8'))
for k, idx in enumerate((39,49)):
    s = Path(f'work/e-cell-{k}.py').read_text(encoding='utf-8')
    ast.parse(s)
    assert 'fr_model_np_d192.pt' in s or '_f3_load' in s
    n['cells'][idx]['source'] = s
m = json.loads((src/'kernel-metadata.json').read_text(encoding='utf-8'))
m.update(id='krishnaanchal/casmi26-sub-e-frnet2x',title='CASMI26 Sub E FRNet2x',is_private=True)
m['kernel_sources'].append('krishnaanchal/casmi-frnet-np-v1')
assert not any('extlib2' in s for s in m['dataset_sources'])
data=json.dumps(n)
assert len(data.encode()) < 1_000_000
(dst/'notebook.ipynb').write_text(data,encoding='utf-8')
(dst/'kernel-metadata.json').write_text(json.dumps(m,indent=2),encoding='utf-8')
print('Sub E AST and metadata verified')
