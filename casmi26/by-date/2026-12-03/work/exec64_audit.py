from pathlib import Path
import json,ast,hashlib,difflib,re
r=Path('casmi26_gold')
def nb(d):
 p=next(d.glob('*.ipynb'))
 return [''.join(c['source']) for c in json.loads(p.read_text(encoding='utf-8-sig'))['cells'] if c['cell_type']=='code']
def m(d):return json.loads((d/'kernel-metadata.json').read_text(encoding='utf-8-sig'))
def mounts(x):return set(sum([x.get(k,[]) for k in ('dataset_sources','kernel_sources','model_sources')],[]))
def norm(s):
 try:return ast.dump(ast.parse(s),include_attributes=False)
 except SyntaxError:return s
k=r/'sub_k0_base0512'
p52=next((r/'audit_0520_refresh').glob('kozykappa*-overlay-ice-gl'))
if '-nlc-' in p52.name:p52=next(d for d in (r/'audit_0520_refresh').glob('kozykappa*-overlay-ice-gl') if '-nlc-' not in d.name)
for d in (r/'audit_0521').iterdir():
 if not d.is_dir():continue
 src=nb(d);meta=m(d)
 print(d.name,len(src),'new',sorted(mounts(meta)-mounts(m(k))),'removed',sorted(mounts(m(k))-mounts(meta)))
 print('K0 shared',sum(norm(s) in {norm(t) for t in nb(k)} for s in src))
 b=nb(p52); diff=difflib.SequenceMatcher(a=[norm(s) for s in b],b=[norm(s) for s in src],autojunk=False)
 print('vs overlay 0520',[(a,i,j,k,l) for a,i,j,k,l in diff.get_opcodes() if a!='equal'])
 for a,i,j,start,stop in diff.get_opcodes():
  if a=='equal':continue
  for n in range(start,stop):
   f=d/f'cell{n:02}.txt';f.write_text(src[n],encoding='utf8')
   print(n, len(src[n]),src[n].splitlines()[0][:140] if src[n].splitlines() else '')

