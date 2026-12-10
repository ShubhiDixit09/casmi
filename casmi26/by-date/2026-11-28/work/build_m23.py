import ast,json,sys
from pathlib import Path
g=Path('casmi26_gold')
v=json.loads((g/'m18_preflight/notebook.ipynb').read_bytes())['cells'][0]['source']
head=ast.literal_eval(next(x.args[0] for x in ast.walk(ast.parse(v)) if isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr=='write_text')).split('predictor = FioraSpectrumPredictor',1)[0]
pin="""best=next(p for p in root.rglob('fiora_timstof_best.pt') if 'casmi26-fiora-timstof-ft' in p.parts)
with best.open('rb') as stream:
    assert hashlib.file_digest(stream,'sha256').hexdigest()=='f055f4876db8b595196a60b0608a4d0829c09249b360003e034200b53dd91ad8'
"""
meta=json.loads((g/'m18_preflight/kernel-metadata.json').read_bytes())
kind=sys.argv[1]
if kind=='eval':
 slug='casmi26-m23-fiora-neg-eval'; d=g/'m23_eval'
 h=(g/'scripts/m15d.py').read_text()
 f=next(a for a in ast.parse(h).body if isinstance(a,ast.FunctionDef) and a.name=='panel_lists')
 payload=head+pin+'\n'+ast.get_source_segment(h,f)+'\n'+(g/'fiora/scoring.py').read_text()+'\n'+(g/'scripts/m23_eval.py').read_text()
 meta['dataset_sources']+=['dmitriigluzdov/casmi26-fold-safe-fpnet','dmitriigluzdov/casmi26-natural-product-panel-benchmark','ishankarnick/casmi26-vt0','ishankarnick/casmi26-vtlp']
 meta['kernel_sources'].append('krishnaanchal/casmi26-fiora-timstof-ft')
else:
 slug='casmi26-sim-coconut-neg-corpus'; d=g/'sim_coconut_neg_corpus'
 worker=head.replace('os.environ["CUDA_VISIBLE_DEVICES"]="0"\n','')
 a=worker.index('subprocess.run('); b=worker.index('sys.path.insert',a)
 worker=worker[:a]+worker[b:]
 worker+=pin+'\n'+(g/'scripts/m23_worker.py').read_text()
 compile(worker,'worker','exec')
 payload='WORKER='+repr(worker)+'\n'+(g/'scripts/m23_corpus.py').read_text()
 meta['dataset_sources']=['metric/rdkit-2026-3-3-wheel','ahmedberatozer/casmi26-fiora-os-v1']
 meta['kernel_sources']=['krishnaanchal/casmi26-fiora-timstof-ft','krishnaanchal/casmi26-sim-coconut-corpus']
compile(payload,'payload','exec')
source='''import subprocess,sys
from pathlib import Path
p=Path('/tmp/m23.py')
p.write_text('''+repr(payload)+''')
with subprocess.Popen([sys.executable,'-u',str(p)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as job:
    last=[]
    for line in job.stdout:
        if line.startswith('M23|'): print(line.rstrip(),flush=True)
        elif line.strip(): last=(last+[line.strip()])[-4:]
    if job.wait(): print('M23|ERROR|'+'|'.join(last)[:420],flush=True)
'''
compile(source,'notebook','exec')
d.mkdir(exist_ok=True)
meta.update(id='krishnaanchal/'+slug,title=slug)
(d/'kernel-metadata.json').write_text(json.dumps(meta))
(d/'notebook.ipynb').write_text(json.dumps(dict(cells=[dict(cell_type='code',source=source,metadata={},outputs=[],execution_count=None)],metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),nbformat=4,nbformat_minor=4)))

