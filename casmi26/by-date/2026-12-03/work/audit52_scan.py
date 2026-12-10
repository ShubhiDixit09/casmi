import ast, base64, gzip, hashlib, json, re, sys
from collections import Counter
from pathlib import Path
root=Path('casmi26_gold/audit_0520_refresh')
k0=Path('casmi26_gold/sub_k0_base0512')
def read(p): return p.read_text(encoding='utf-8-sig')
def notebook(d):
    files=list(d.glob('*.ipynb'))+list(d.glob('*.py'))
    p=files[0]
    if p.suffix=='.py': return p,[read(p)],[]
    cells=json.loads(read(p))['cells']
    return p,[''.join(c['source']) for c in cells if c['cell_type']=='code'],[''.join(c['source']) for c in cells if c['cell_type']=='markdown']
def sha(s): return hashlib.sha256(s.encode()).hexdigest()
def payload(s):
    for m in re.finditer(r'(?m)^([A-Z_][A-Z_0-9]*)[ \t]*=[ \t]*[rubfRUBF]*(["\x27]{1,3})([A-Za-z0-9+/=\r\n]{300,})\2',s):
        try:
            data=base64.b64decode(m[3]); raw=gzip.decompress(data).decode()
        except (ValueError,OSError,UnicodeError,EOFError): continue
        yield m[1],raw
def strings(s):
    try: tree=ast.parse(s)
    except SyntaxError: return []
    return [x.value for x in ast.walk(tree) if isinstance(x,ast.Constant) and isinstance(x.value,str) and '\n' in x.value and len(x.value)>250 and re.search(r'(?m)^(?:from|import|def|class) ',x.value)]
def assets(m): return set(sum((m.get(k,[]) for k in ['dataset_sources','kernel_sources','model_sources']),[]))
_,bc,_=notebook(k0)
bm=json.loads(read(k0/'kernel-metadata.json'))
inventory={}
details=root/'expanded';details.mkdir(exist_ok=True)
for d in sorted(root.iterdir()):
    if not (d/'kernel-metadata.json').is_file():continue
    p,c,md=notebook(d);m=json.loads(read(d/'kernel-metadata.json'))
    dst=details/d.name;dst.mkdir(exist_ok=True)
    blocks={}
    for i,s in enumerate(c):
        blocks[f'cell{i:02}']=s
        for name,t in payload(s):
            try:
                obj=json.loads(t)
                if isinstance(obj,dict) and 'cells' in obj:
                    for j,h in enumerate(obj['cells']):
                        if h.get('cell_type')=='code': blocks[f'{name}_{j:02}']=''.join(h['source'])
                    continue
                if isinstance(obj,list):
                    for j,h in enumerate(obj):
                        if isinstance(h,str): blocks[f'{name}_{j:02}']=h
                        elif isinstance(h,dict) and 'source' in h: blocks[f'{name}_{j:02}']=''.join(h['source'])
                    continue
            except (ValueError,TypeError): pass
            blocks[name]=t
        for j,t in enumerate(strings(s)):blocks[f'cell{i:02}_runner{j:02}']=t
    for name,t in blocks.items(): (dst/(name+'.txt')).write_text(t,encoding='utf8')
    if md: (dst/'markdown.txt').write_text('\n\n'.join(md),encoding='utf8')
    inv=dict(slug=m['id'],source_sha=hashlib.sha256(p.read_bytes()).hexdigest(), code=len(c),outer_shared=sum(sha(s) in {sha(t) for t in bc} for s in c),outer_sha=[sha(s) for s in c],embedded={k:sha(v) for k,v in blocks.items() if not re.fullmatch(r'cell\d+',k)},added=sorted(assets(m)-assets(bm)),removed=sorted(assets(bm)-assets(m)),metadata=m)
    inventory[d.name]=inv
    print(d.name, len(c),inv['outer_shared'],len(inv['embedded']), 'adds=',','.join(inv['added']))
(root/'inventory.json').write_text(json.dumps(inventory,indent=2),encoding='utf8')
