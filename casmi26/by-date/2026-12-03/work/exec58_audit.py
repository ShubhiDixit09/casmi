import ast,base64,hashlib,json,lzma,re
from pathlib import Path
k0=Path('casmi26_gold/sub_k0_base0512')
def read(d):return json.loads(next(d.glob('*.ipynb')).read_text(encoding='utf-8-sig'))
def cells(d):return [''.join(c['source']) for c in read(d)['cells'] if c['cell_type']=='code']
base=cells(k0)
for slug in ('not-not-not-m','not-not-not-motu'):
    d=Path('work/exec58-'+slug); c=cells(d)
    print(slug,len(c),sum(x in base for x in c))
    for i,s in enumerate(c):
        if s in base: continue
        decoded=[]
        if '_v66ag_body =' in s:
            for n in ast.walk(ast.parse(s)):
                if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='b85decode':
                    decoded.append(lzma.decompress(base64.b85decode(ast.literal_eval(n.args[0]))).decode())
        for t in [s,*decoded]:
            for line in t.splitlines():
                if len(line)<160 and re.search(r'^(NLC_|AGREE_|ANALOG_MODE|ICEGL_GL_POLICY|ICEGL_|NPX_|NPF_|E180X_|VT_RULE|# =====|.*?formula_consensus.*apply|.*?analog_ranker3\.txt.*)',line) and 'A' in line:
                    print(i,line)
    vals=[hashlib.sha256(m.group(1).encode()).hexdigest() for s in c for m in re.finditer(r"FROZEN_B64\s*=\s*['\x22]([A-Za-z0-9+/=]+)",s)]
    print('frozen',vals)
