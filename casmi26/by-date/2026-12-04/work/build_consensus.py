import json
from pathlib import Path
d=Path('casmi26_gold/multispectrum_consensus')
s='\n'.join((d/f).read_text() for f in ['rank.py','study.py'])
compile(s,'consensus','exec')
template=d.parent/'selective_override'
n=json.loads((template/'notebook.ipynb').read_text());n['cells'][0]['source']=s.splitlines(True)
(d/'notebook.ipynb').write_text(json.dumps(n))
m=json.loads((template/'kernel-metadata.json').read_text())
m.update(id='krishnaanchal/casmi26-multispectrum-consensus',title='casmi26-multispectrum-consensus',kernel_sources=['krishnaanchal/casmi-fpnet-v2-holdout'])
m['dataset_sources']=[v for v in m['dataset_sources'] if 'panel-benchmark' not in v]
(d/'kernel-metadata.json').write_text(json.dumps(m))
