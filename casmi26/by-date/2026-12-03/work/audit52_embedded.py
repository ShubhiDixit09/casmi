import ast,base64,lzma,hashlib,json
from pathlib import Path
root=Path('casmi26_gold/audit_0520_refresh')
out={}
for d in (root/'expanded').iterdir():
    hits=[]
    for p in d.glob('cell*.txt'):
        s=p.read_text(encoding='utf8')
        if 'b85decode' not in s: continue
        try: tree=ast.parse(s)
        except SyntaxError:continue
        for n in ast.walk(tree):
            if not isinstance(n,ast.Dict):continue
            for k,v in zip(n.keys,n.values):
                if not (isinstance(k,ast.Constant) and isinstance(k.value,str) and isinstance(v,ast.Tuple) and len(v.elts)==2):continue
                a,b=v.elts
                if not all(isinstance(x,ast.Constant) and isinstance(x.value,str) for x in (a,b)) or len(a.value)!=64 or len(b.value)<300:continue
                try: raw=lzma.decompress(base64.b85decode(b.value))
                except (lzma.LZMAError,ValueError):continue
                sha=hashlib.sha256(raw).hexdigest()
                hits.append(dict(file=k.value,sha=sha,embedded_pin_matches=sha==a.value,cell=p.stem))
                if k.value.endswith('.py') and Path(k.value).name==k.value:
                    (d/('embedded_'+k.value+'.txt')).write_bytes(raw)
    if hits: out[d.name]=hits
(root/'embedded_artifacts.json').write_text(json.dumps(out,indent=2))
from collections import defaultdict
g=defaultdict(list)
for k,v in out.items():g[tuple((x['file'],x['sha']) for x in v)].append(k)
for hs,x in g.items(): print(len(x), x[0],hs)
