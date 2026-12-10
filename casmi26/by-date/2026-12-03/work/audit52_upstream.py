import ast,base64,lzma,re,hashlib,json
from pathlib import Path
root=Path('casmi26_gold/audit_0520_refresh')
dct={}
for d in (root/'expanded').iterdir():
 out={}
 for f in d.glob('cell*.txt'):
  s=f.read_text(encoding='utf8')
  if '_v66ag_body =' not in s:continue
  calls=[n for n in ast.walk(ast.parse(s)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='b85decode']
  for idx,n in enumerate(calls):
   b=lzma.decompress(base64.b85decode(ast.literal_eval(n.args[0])))
   h=hashlib.sha256(b).hexdigest()
   if h not in s:raise ValueError(f)
   nm=f'{f.stem}_upstream{idx}.txt'
   (d/nm).write_bytes(b)
   out[nm]=h
 if out:dct[d.name]=out
(root/'compressed_upstream_cells.json').write_text(json.dumps(dct,indent=2))
print(len(dct),sum(map(len,dct.values())),len({tuple(x.values()) for x in dct.values()}))
