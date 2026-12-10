import json,re,hashlib
from pathlib import Path
from difflib import SequenceMatcher
g=Path('casmi26_gold')
def open_nb(d):
 d=Path(d)
 m=json.loads((d/'kernel-metadata.json').read_text(encoding='utf-8-sig'))
 n=json.loads((d/m['code_file']).read_text(encoding='utf-8-sig'))
 cells=[''.join(c['source']).strip() for c in n['cells'] if c['cell_type']=='code']
 return m,n,cells
k=open_nb(g/'sub_k0_base0512')
old=open_nb(g/'audit_0522/not-not-not-motu')
for d in [Path('work/exec72-0521'), *sorted((g/'audit_0522').iterdir())]:
 if not (d/'kernel-metadata.json').exists():continue
 m,n,c=open_nb(d)
 print('\n',m['id'],n['metadata'].get('kaggle',{}).get('scriptVersionId'),len(c))
 for tag,b in [('K0',k),('0.520',old)] if 'cuteee' in m['id'] else [('K0',k)]:
  for src in ('dataset_sources','kernel_sources'):
   print(tag,src,'+',sorted(set(m.get(src,[]))-set(b[0].get(src,[]))),'-',sorted(set(b[0].get(src,[]))-set(m.get(src,[]))))
  sm=SequenceMatcher(None,b[2],c,autojunk=False)
  for op,i,j,x,y in sm.get_opcodes():
   if op=='equal':continue
   print(op,(i,j),(x,y),[(idx,re.sub(r'\s+',' ',c[idx][:120]),len(c[idx])) for idx in range(x,min(y,x+6))])
 dest=Path('work/exec72-src')/d.name;dest.mkdir(exist_ok=True)
 for i,s in enumerate(c):(dest/f'{i:02}.py').write_text(s,encoding='utf8')
