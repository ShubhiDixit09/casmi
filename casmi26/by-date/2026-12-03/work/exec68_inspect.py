import json,re
from pathlib import Path
p=Path('casmi26_gold/sub_s2_0512_stage2_reranker/notebook.ipynb')
for i,c in enumerate(json.loads(p.read_text(encoding='utf8'))['cells']):
 for l in ''.join(c['source']).splitlines():
  if 0<len(l)<400 and re.search(r'direct_lib_sim|effective_query_spectra|library_max|s2_h1n1',l):print(i,l)
