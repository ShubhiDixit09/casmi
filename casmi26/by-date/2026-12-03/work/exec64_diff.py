from pathlib import Path
import ast,json,difflib,hashlib,base64,lzma
r=Path('casmi26_gold')
def c(d):return [''.join(x['source']) for x in json.loads(next(d.glob('*.ipynb')).read_text(encoding='utf-8-sig'))['cells'] if x['cell_type']=='code']
b=c(next(d for d in (r/'audit_0520_refresh').glob('kozykappa*-overlay-ice-gl') if '-nlc-' not in d.name))
for d in (r/'audit_0521').iterdir():
 if not d.is_dir():continue
 t=c(d)
 pairs=[(35,35)] if d.name.startswith('kozy') else [(31,31),(34,34),(35,36)]
 for a,z in pairs:
  print(d.name,a,z)
  diff=''.join(difflib.unified_diff(b[a].splitlines(keepends=True),t[z].splitlines(keepends=True),n=0))
  (d/f'diff_{z:02}.txt').write_text(diff,encoding='utf8')
  print('\n'.join(x[:200] for x in diff.splitlines() if x.startswith(('+','-')) and len(x)<280)[:4500])
 for s in t:
  if 'analog_ranker3.txt' not in s or 'b85decode' not in s: continue
  for x in ast.walk(ast.parse(s)):
   if isinstance(x,ast.Dict):
    for k,v in zip(x.keys,x.values):
     if isinstance(k,ast.Constant) and k.value=='analog_ranker3.txt' and isinstance(v,ast.Tuple):
      raw=lzma.decompress(base64.b85decode(ast.literal_eval(v.elts[1])))
      print('RANKER_SHA',hashlib.sha256(raw).hexdigest())
