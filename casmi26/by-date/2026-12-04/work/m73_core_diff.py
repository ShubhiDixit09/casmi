import json,difflib
from pathlib import Path
def s(d,i):
 n=json.loads((Path('casmi26_gold')/d/'notebook.ipynb').read_text(encoding='utf8'))
 return ''.join(n['cells'][i]['source']).splitlines()
for x in difflib.unified_diff(s('sub_k2_0512_fioraneg',11),s('sub_p1_0513_pinned_h1n1',12)):
 print(x[:250])
