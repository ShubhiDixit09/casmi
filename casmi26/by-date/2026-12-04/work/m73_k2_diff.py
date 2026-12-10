import difflib,json
from pathlib import Path
r=Path('casmi26_gold')
def cells(d):
 p=r/d/'notebook.ipynb'
 return [(i,''.join(c['source']).strip()) for i,c in enumerate(json.loads(p.read_text(encoding='utf8'))['cells']) if c['cell_type']=='code']
a=cells('sub_k2_0512_fioraneg')
b=cells('sub_p1_0513_pinned_h1n1')
for tag,i,j,k,l in difflib.SequenceMatcher(None,[x[1] for x in a],[x[1] for x in b],autojunk=False).get_opcodes():
 if tag!='equal':print(tag,[x[0] for x in a[i:j]],[x[0] for x in b[k:l]])
