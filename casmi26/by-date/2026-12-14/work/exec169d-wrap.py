import ast,base64,hashlib,json,math,statistics,symtable,zlib
from pathlib import Path
p=Path('casmi26_gold/sub_s1_532_fiora_r21/notebook.ipynb')
raw=p.read_bytes(); nb=json.loads(raw)
backup=json.loads(Path('work/exec169b-s1-backup/notebook_precompact.ipynb').read_bytes())
def src(c):return ''.join(c['source'])
def key(s):return ast.dump(ast.parse(s),include_attributes=False)
def encoded(compact=False):return json.dumps(nb,ensure_ascii=True,**({'separators':(',',':')} if compact else {})).encode()
def sizes():return len(encoded(True)),len(encoded())
def pack(s):return base64.b64encode(zlib.compress(s.encode(),9)).decode()
def unpack(b):return zlib.decompress(base64.b64decode(b))
def sha(b):return hashlib.sha256(b).hexdigest()
candidates=[]
for i,(c,old) in enumerate(zip(nb['cells'],backup['cells'],strict=True),1):
 if c['cell_type']!='code' or c.get('id','').startswith('s1-hook-'):continue
 s,ref=src(c),src(old)
 if s.startswith('%%writefile '):
  line,_,_ = s.partition('\n')
  tokens=line.split()
  if len(tokens) not in (2,3) or len(tokens)==3 and tokens[1]!='-a':continue
  target=tokens[-1]
  body=ref.partition('\n')[2]
  b=pack(body)
  mode='ab' if len(tokens)==3 else 'wb'
  wrapper=f'import base64, os, zlib\n_p = {target!r}; os.makedirs(os.path.dirname(_p) or ".", exist_ok=True)\nwith open(_p, {mode!r}) as _s1_file:\n _s1_file.write(zlib.decompress(base64.b64decode({b!r})))\n'
  kind='writefile'
 else:
  try:
   compile(ref,f'cell-{i}','exec')
   assert key(s)==key(ref)
  except (SyntaxError,AssertionError):continue
  body=ref;b=pack(body)
  wrapper=f'import base64 as _s1wrap_b64, zlib as _s1wrap_zlib\nexec(compile(_s1wrap_zlib.decompress(_s1wrap_b64.b64decode({b!r})).decode("utf-8"), "s1-cell-{i}", "exec"), globals())\n'
  kind='python'
 saving=len(json.dumps(s))-len(json.dumps(wrapper))
 if saving>0:candidates.append((saving,i,kind,b,body,wrapper))
for i in sorted((i for i,c in enumerate(nb['cells'],1) if c['cell_type']=='code'),key=lambda i:len(src(nb['cells'][i-1]).encode()),reverse=True)[:5]:
 s=src(nb['cells'][i-1])
 print('CLASSIFY',i,len(s.encode()),'writefile' if s.startswith('%%writefile ') else 'python',next((v[0] for v in candidates if v[1]==i),0))
wrapped={}
for saving,i,kind,b,body,wrapper in sorted(candidates,reverse=True):
 if max(sizes())<920000:break
 decoded=unpack(b)
 assert sha(decoded)==sha(body.encode()) and decoded==body.encode()
 nb['cells'][i-1]['source']=wrapper
 wrapped[i]=(kind,b,sha(decoded))
for i,(c,o) in enumerate(zip(nb['cells'],backup['cells'],strict=True),1):
 if c['cell_type']!='code':continue
 s=src(c)
 compile(s.partition('\n')[2] if s.startswith('%%writefile ') else s,f'cell-{i}','exec')
 if i in wrapped:
  kind,b,digest=wrapped[i]
  calls=[a for a in ast.walk(ast.parse(s)) if isinstance(a,ast.Constant) and a.value==b]
  assert len(calls)==1
  decoded=unpack(calls[0].value)
  ref=src(o).partition('\n')[2] if kind=='writefile' else src(o)
  assert sha(decoded)==digest==sha(ref.encode()) and decoded==ref.encode()
  if kind=='python':assert key(decoded)==key(ref)
 elif c.get('id','').startswith('s1-hook-'):
  b,=[a.value for a in ast.walk(ast.parse(s)) if isinstance(a,ast.Constant) and isinstance(a.value,str) and len(a.value)>300]
  decoded=unpack(b).decode()
  assert key(decoded)==key(src(o))
  symtable.symtable(decoded,c['id'],'exec')
  Path(f'work/exec169d-{c["id"]}.py').write_text(decoded,encoding='utf-8')
  names={'before_hour','tail_rank','s1_fixture','r21_allowed','enabled','insert_r21','r21_fixture'}
  mod=ast.Module(body=[f for f in ast.parse(decoded).body if isinstance(f,ast.FunctionDef) and f.name in names],type_ignores=[])
  scope=dict(math=math,fmean=statistics.fmean,pstdev=statistics.pstdev)
  exec(compile(mod,'fixture','exec'),scope)
  scope['s1_fixture' if c['id'].endswith('1') else 'r21_fixture']()
 else:
  assert key(s)==key(src(o))
m=json.loads(p.with_name('kernel-metadata.json').read_text())
assert [len(m[k]) for k in ('competition_sources','dataset_sources','kernel_sources','model_sources')]==[1,26,2,0]
a,b=sizes()
p.write_bytes(encoded(True))
for i,(kind,_,digest) in wrapped.items():print('PAYLOAD',i,kind,digest)
receipt=f'wrapped_cells={",".join(f"{i}:{v[0]}" for i,v in wrapped.items())}|before_bytes={len(raw)}|after_bytes={a}|cli_bytes={b}|sha256_exact=True|selftest=PASS|mounts=1/26/2/0'
print(('SUB_S1_ZLIB_PASS|' if max(a,b)<920000 else 'SUB_S1_ZLIB_SIZE_HOLD|')+receipt)
assert max(a,b)<920000
