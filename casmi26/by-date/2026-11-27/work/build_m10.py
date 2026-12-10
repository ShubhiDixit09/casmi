import ast,json
from pathlib import Path
g=Path('casmi26_gold'); p=g/'scripts'; d=g/'m10'; d.mkdir(exist_ok=True)
h=(p/'m07_glacier.py').read_text()
prep=h[h.index('tag ='):h.index('gl =')]+h[h.index('parquet ='):h.index('train=pd')]+h[h.index('bits=np.load'):h.index('items=[]')]
worker=(p/'vt_glacier_worker.py').read_text().split("if __name__ ==",1)[0]
spec=(p/'sub_f_overlay.py').read_text().split('def _vt_glacier_rerank',1)[0]
s='import sys,time,subprocess\nfrom pathlib import Path\nimport numpy as np\nimport pandas as pd\nimport torch\nroot=Path("/kaggle/input")\nstarted=time.monotonic()\n'+worker+'\n'+spec+'\nPREP='+repr(prep)+'\n'+(p/'m10.py').read_text()
ast.parse(prep);ast.parse(s)
name='casmi26-m10-glacier-duel'
(d/'notebook.ipynb').write_text(json.dumps(dict(cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=s.splitlines(True))],metadata=dict(kernelspec=dict(display_name='Python 3',name='python3',language='python')),nbformat=4,nbformat_minor=4)),encoding='utf8')
m=json.loads((g/'m09/kernel-metadata.json').read_text());m.update(id='krishnaanchal/'+name,title=name,code_file='notebook.ipynb',dataset_sources=m['dataset_sources'][:4])
(d/'kernel-metadata.json').write_text(json.dumps(m))

