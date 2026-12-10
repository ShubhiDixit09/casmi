import ast,json
from pathlib import Path
g=Path('casmi26_gold');d=g/'m11';d.mkdir(exist_ok=True)
worker=(g/'scripts/m11_sim_worker.py').read_text()
code='SIM_WORKER='+repr(worker)+'\n'+(g/'scripts/m11.py').read_text()
ast.parse(worker);ast.parse(code)
name='casmi26-m11-pilot'
nb=dict(cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=code.splitlines(True))],metadata=dict(kernelspec=dict(display_name='Python 3',name='python3',language='python')),nbformat=4,nbformat_minor=4)
(d/'notebook.ipynb').write_text(json.dumps(nb),encoding='utf8')
m=json.loads((g/'m10/kernel-metadata.json').read_text())
m.update(id='krishnaanchal/'+name,title=name,dataset_sources=m['dataset_sources'][:3]+['ishankarnick/casmi26-vt0','kyuoma45/casmi26-o-coconut-bank'],kernel_sources=['krishnaanchal/casmi-fpnet-v2-holdout'])
(d/'kernel-metadata.json').write_text(json.dumps(m))

