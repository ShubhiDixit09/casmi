import ast,hashlib,json
from pathlib import Path
d=Path('casmi26_gold/sub_p2_0513_resid_s2')
nb=json.loads((d/'notebook.ipynb').read_text(encoding='utf8'))
m=json.loads((d/'kernel-metadata.json').read_text())
first=ast.parse(''.join(nb['cells'][0]['source'])).body[0]
digest=hashlib.sha256(ast.literal_eval(first.value).encode()).hexdigest()
if digest!='2a0cb5f621e46dd060d3035f8468166cdb4212d104abbf83d0dc7610511e83c3':
 raise ValueError(digest)
if nb['metadata']['kernelspec']['name']!='python3':raise ValueError('Kernel')
for k in ('dataset_sources','kernel_sources'):
 if any(x in source.lower() for source in m[k] for x in ('ahmedberatozer','extlib2','saner')):raise ValueError('Mount provenance')
print(digest, nb['metadata']['kernelspec']['name'],[len(m[k+'_sources']) for k in ('competition','dataset','kernel')])
