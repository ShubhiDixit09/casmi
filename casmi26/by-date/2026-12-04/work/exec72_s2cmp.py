import json,difflib
from pathlib import Path
def cells(p):return [''.join(c['source']).strip() for c in json.loads(p.read_text(encoding='utf-8-sig'))['cells']]
a=cells(Path('casmi26_gold/sub_s2_0512_stage2_reranker/notebook.ipynb'))
b=cells(next(Path('work/exec72-s2').glob('*.ipynb')))
print('S2 local/remote code differences',[(i,len(x),len(y)) for i,(x,y) in enumerate(zip(a,b)) if x!=y])
