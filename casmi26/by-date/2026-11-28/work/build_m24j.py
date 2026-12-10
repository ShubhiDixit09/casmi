import ast,base64,json,sys
from pathlib import Path
g=Path('casmi26_gold');sys.path.insert(0,str(g/'scripts'))
from build_simnp_sub import source,cell_with,assignment,replace_once,replace_value,verify_cells
b=g/'sub_i0_base0511';d=g/'sub_j_fiora_neg';d.mkdir(exist_ok=True)
nb=json.loads((b/'notebook.ipynb').read_bytes())
v=json.loads((g/'m18_preflight/notebook.ipynb').read_bytes())['cells'][0]['source']
head=ast.literal_eval(next(x.args[0] for x in ast.walk(ast.parse(v)) if isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr=='write_text')).split('predictor = FioraSpectrumPredictor',1)[0]
pin="""best=next(p for p in root.rglob('fiora_timstof_best.pt') if 'casmi26-fiora-timstof-ft' in p.parts)
with best.open('rb') as stream:
    assert hashlib.file_digest(stream,'sha256').hexdigest()=='f055f4876db8b595196a60b0608a4d0829c09249b360003e034200b53dd91ad8'
"""
worker=head+pin+'\n'+(g/'fiora/scoring.py').read_text()+'\n'+(g/'scripts/m24_subj_worker.py').read_text()
driver=(g/'scripts/m24_subj_driver.py').read_text()
compile(worker,'worker','exec');compile(driver,'driver','exec')
vt=cell_with(nb['cells'],'def _vt_overlay(is_rerun):')
t=source(vt);files=ast.literal_eval(assignment(t,'_VT_FILES'))
r=base64.b64decode(files['vt_runner.py']).decode()
r=replace_once(r,'    if NEURAL and res:',"""    fiora = {}
    if NEURAL and res:
        try:
            from _fiora_neg_driver import run_scores
            fiora = run_scores({k:v['smiles'][:25] for k,v in res.items()}, TEST, 'vt', budget=600.)
        except Exception as e:
            if MAXM:
                raise
            print(f'[fiora-neg] VT fallback {type(e).__name__}: {str(e)[:140]}', flush=True)
    if NEURAL and res:""")
r=replace_once(r,'                    vc.neural_rerank(d, scores, wts, NEURAL_K)',"""                    if m in fiora:
                        values = np.asarray(fiora[m],np.float64)
                        finite = np.isfinite(values)
                        if finite.sum()>=2:
                            v = values[finite]
                            signal = np.zeros(len(d['smiles']),np.float64)
                            signal[np.flatnonzero(finite)] = (v-v.mean())/max(v.std(),1e-8)
                            d['_fiora_z'] = signal
                    vc.neural_rerank(d, scores, wts, NEURAL_K)""")
core=base64.b64decode(files['vt_core.py']).decode()
core=replace_once(core,"    comb = np.asarray(d['s'][:n], np.float64).copy()","    comb = np.asarray(d['s'][:n], np.float64).copy()\n    extra = d.pop('_fiora_z', None)\n    if extra is not None:\n        comb += .20*np.asarray(extra[:n],np.float64)")
assert 'TEST' in r[:5000]
for name,code in [('vt_runner.py',r),('vt_core.py',core),('_fiora_neg_driver.py',driver)]:
 compile(code,name,'exec');files[name]=base64.b64encode(code.encode()).decode()
t=replace_value(t,'_VT_FILES',files)
t=replace_once(t,'_vt_rerun = bool',f"""from pathlib import Path
Path('/kaggle/working/_fiora_neg_worker.py').write_text({worker!r},encoding='utf8')

_vt_rerun = bool""")
t=replace_once(t,'if not _vt_rerun:\n    _smoke_submission',"""from _fiora_neg_driver import rerank_tail as _fiora_tail
_fiora_tail('/kaggle/working/submission.csv', _vt_find('test.parquet'), _vt_rerun)
if not _vt_rerun:
    _smoke_submission""")
vt['source']=t
verify_cells(nb['cells'])
raw=json.dumps(nb,ensure_ascii=False,separators=(',',':')).encode();assert len(raw)<1000000
(d/'notebook.ipynb').write_bytes(raw)
m=json.loads((b/'kernel-metadata.json').read_bytes());slug='casmi26-sub-j-fiora-neg'
m.update(id='krishnaanchal/'+slug,title=slug);m['dataset_sources'].append('ahmedberatozer/casmi26-fiora-os-v1');m['kernel_sources'].append('krishnaanchal/casmi26-fiora-timstof-ft')
(d/'kernel-metadata.json').write_text(json.dumps(m))
print('Sub J',len(raw))

