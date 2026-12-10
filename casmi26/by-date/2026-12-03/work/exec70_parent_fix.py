import ast,base64,gzip,json
from pathlib import Path
r=Path('casmi26_gold')
p=r/'sub_s2_0512_stage2_reranker'
h=p/'stage2_parent_consensus.py'
prefix='PS_TOL = .02\nPS_TOPK = 60\n\n'
source=h.read_text(encoding='utf8')
if 'PS_TOPK =' not in source:h.write_text(prefix+source,encoding='utf8')
for dest,idx,tag in [(p,57,'S2_RUNNER'),(r/'exec67_s2_live_cpu',1,'RUNNER')]:
 f=dest/'notebook.ipynb'
 n=json.loads(f.read_text(encoding='utf8'))
 s=''.join(n['cells'][idx]['source'])
 a=next(t for t in ast.parse(s).body if isinstance(t,ast.Assign) and isinstance(t.targets[0],ast.Name) and t.targets[0].id==tag)
 old=ast.get_source_segment(s,a.value)
 if tag=='RUNNER':
  code=ast.literal_eval(a.value)
  new=repr(prefix+code)
 else:
  b=ast.literal_eval(a.value.func.value.args[0].args[0])
  code=gzip.decompress(base64.b64decode(b)).decode()
  new='_s2_gzip.decompress(_s2_b64.b64decode('+repr(base64.b64encode(gzip.compress((prefix+code).encode(),mtime=0)).decode())+')).decode("utf8")'
 compile(prefix+code,'runner','exec')
 s=s.replace(old,new,1)
 compile(s,'cell','exec')
 n['cells'][idx]['source']=s
 f.write_text(json.dumps(n,ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf8')
