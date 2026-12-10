import ast,base64,json,zlib
from pathlib import Path
g=Path('casmi26_gold'); b=g/'base_0509'; d=g/'sub_f_vt_glacier'
nb=json.loads((b/'notebook.ipynb').read_text(encoding='utf8'))
def src(c): return ''.join(c['source'])
vt=next(c for c in reversed(nb['cells']) if c['cell_type']=='code' and 'def _vt_overlay(' in src(c))
code=src(vt)
bundle='_VT_GL_WORKER = '+repr((g/'scripts/vt_glacier_worker.py').read_text())+'\n'+(g/'scripts/sub_f_overlay.py').read_text()
code=code.replace('def _vt_overlay(',bundle+'\n\ndef _vt_overlay(',1)
needle='    for mid, x in zip(sub.molecule_id, sub.smiles):'
assert code.count(needle)==1
vt['source']=code.replace(needle,'    _vt_glacier_rerank(R, test, strat, is_rerun, w_gl=0.75, kn=20, budget_s=900.0, session_end_h=8.60)\n'+needle)+"""
if not _vt_rerun:
    _sf = pd.read_csv('/kaggle/working/submission.csv', dtype=str, keep_default_na=False)
    _sf_expected = pd.read_csv(_vt_find('sample_submission.csv'), dtype=str)
    assert list(_sf.columns) == ['molecule_id','smiles'] and _sf.molecule_id.is_unique
    assert set(_sf.molecule_id) == set(_sf_expected.molecule_id)
    assert all(1 <= len(x.split(';')) <= 25 and all(x.split(';')) for x in _sf.smiles)
    print(f'[sub-f-validation] rows={len(_sf)} sample_ids_match=true', flush=True)
"""
for c in nb['cells']:
    if c['cell_type']=='code':
        ast.parse(src(c))
        c.update(outputs=[],execution_count=None)
largest=max((c for c in nb['cells'] if c['cell_type']=='code' and c is not vt),key=lambda c:len(src(c)))
original=src(largest)
packed=base64.b85encode(zlib.compress(original.encode(),9)).decode()
largest['source']="import base64, zlib\nexec(compile(zlib.decompress(base64.b85decode("+repr(packed)+")), '<baseline-cell>', 'exec'))"
ast.parse(largest['source'])
assert zlib.decompress(base64.b85decode(packed)).decode()==original
raw=json.dumps(nb,separators=(',',':'),ensure_ascii=False).encode('utf8')
assert len(raw)<1000000,len(raw)
(d/'notebook.ipynb').write_bytes(raw)
m=json.loads((b/'kernel-metadata.json').read_text());m.pop('id_no');m.update(id='krishnaanchal/casmi26-sub-f-vt-glacier',title='CASMI26 Sub F VT GLACIER',is_private=True)
assert len(m['dataset_sources'])==15 and m['kernel_sources']==['popwenman/casmi26-scorer-train-v80']
(d/'kernel-metadata.json').write_text(json.dumps(m))
print(len(raw))

