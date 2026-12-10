import ast,gzip,hashlib,json
from pathlib import Path
p=Path('casmi26_gold/sub_s2_0512_stage2_reranker/notebook.ipynb')
n=json.loads(p.read_text(encoding='utf8'))
def validate(n):
    s=''.join(n['cells'][57]['source'])
    compile(s,'S2 cell','exec')
    a=ast.parse(s).body[0]
    return ast.literal_eval(a.value)
runner=validate(n)
s=''.join(n['cells'][57]['source'])
import base64
payload=base64.b64encode(gzip.compress(runner.encode(),mtime=0)).decode()
s=s.split('\n',1)[1]
s="import base64 as _s2_b64, gzip as _s2_gzip\nS2_RUNNER = _s2_gzip.decompress(_s2_b64.b64decode("+repr(payload)+")).decode('utf8')\n"+s
compile(s,'S2 cell','exec')
if gzip.decompress(base64.b64decode(payload)).decode()!=runner:
    raise ValueError('S2 runner compression mismatch')
n['cells'][57]['source']=s.splitlines(keepends=True)
for cell in n['cells']:
    cell['source']=''.join(cell['source'])
    if cell['cell_type']=='code':
        cell['outputs']=[]
        cell['execution_count']=None
sd=n['cells'][56]['source']
sd_packed=base64.b64encode(gzip.compress(sd.encode(),mtime=0)).decode()
if gzip.decompress(base64.b64decode(sd_packed)).decode()!=sd:
    raise ValueError('S2 SDR compression mismatch')
n['cells'][56]['source']="import gzip as _s2_sd_gzip, base64 as _s2_sd_b64\nexec(compile(_s2_sd_gzip.decompress(_s2_sd_b64.b64decode("+repr(sd_packed)+")).decode('utf8'),'<S2 SDR>', 'exec'))\n"
plain=n['cells'][54]['source']
packed=base64.b64encode(gzip.compress(plain.encode(),mtime=0)).decode()
if gzip.decompress(base64.b64decode(packed)).decode()!=plain:
    raise ValueError('S2 NLC compression mismatch')
n['cells'][54]['source']="import gzip as _s2_nlc_gzip, base64 as _s2_nlc_b64\nexec(compile(_s2_nlc_gzip.decompress(_s2_nlc_b64.b64decode("+repr(packed)+")).decode('utf8'),'<S2 NLC>', 'exec'))\n"
raw=json.dumps(n,ensure_ascii=False,separators=(',',':')).encode()
if len(raw)>=1000000: raise ValueError(f'Notebook size {len(raw)} exceeds 1 MB')
p.write_bytes(raw+b'\n')
print('S2_SOURCE_SIZE_PASS',len(raw)+1)



