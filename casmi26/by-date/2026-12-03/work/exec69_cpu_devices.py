import ast,base64,gzip,json
from pathlib import Path
p=Path('casmi26_gold/sub_s2_0512_stage2_reranker/notebook.ipynb')
n=json.loads(p.read_text(encoding='utf8'))
def replace_literal(source,node,value):
    old=ast.get_source_segment(source,node)
    if source.count(old)!=1:
        raise ValueError('Worker literal is not unique')
    return source.replace(old,repr(value),1)
s=''.join(n['cells'][53]['source'])
for a in ast.walk(ast.parse(s)):
    if isinstance(a,ast.Constant) and isinstance(a.value,str) and 'assert torch.cuda.device_count()==1' in a.value:
        worker=a.value;break
else:raise ValueError('No FIORA worker')
worker=worker.replace('assert torch.cuda.device_count()==1',"""device = os.environ.get('S2_WORKER_DEVICE','cuda:0')
if device not in {'cpu','cuda:0'} or (device == 'cuda:0' and torch.cuda.device_count()!=1):
    raise RuntimeError(f'FIORA device {device} unavailable')""").replace(",best,'cuda:0')",",best,device)")
compile(worker,'<FIORA>','exec')
n['cells'][53]['source']=replace_literal(s,a,worker).splitlines(keepends=True)
s=''.join(n['cells'][55]['source'])
for a in ast.walk(ast.parse(s)):
    if not isinstance(a,ast.Constant) or not isinstance(a.value,str) or len(a.value)<1000:continue
    try: worker=gzip.decompress(base64.b64decode(a.value)).decode()
    except Exception:continue
    if 'def launch_model(' in worker:break
else:raise ValueError('No H1N1 worker')
worker=worker.replace("'--device','cuda',","'--device',os.environ.get('S2_WORKER_DEVICE','cuda').split(':')[0],")
compile(worker,'<H1N1>','exec')
payload=base64.b64encode(gzip.compress(worker.encode(),mtime=0)).decode()
n['cells'][55]['source']=replace_literal(s,a,payload).splitlines(keepends=True)
p.write_text(json.dumps(n,indent=1,ensure_ascii=False)+'\n',encoding='utf8')
