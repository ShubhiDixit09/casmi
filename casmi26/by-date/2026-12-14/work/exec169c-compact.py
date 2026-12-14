import ast,base64,io,json,math,statistics,symtable,tokenize,zlib
from pathlib import Path
p=Path('casmi26_gold/sub_s1_532_fiora_r21/notebook.ipynb')
raw=p.read_bytes(); n=json.loads(raw)
ref=json.loads(Path('work/exec169b-s1-backup/notebook_precompact.ipynb').read_bytes())
def src(c):return ''.join(c['source'])
def astkey(s):return ast.dump(ast.parse(s),include_attributes=False)
def parts(s):
 if s.startswith('%%writefile '):
  a,_,b=s.partition('\n');return a+'\n',b
 return '',s
def strip_python_ast_exact(src,shrink_indent=False):
 head,body=parts(src)
 try:
  expected=astkey(body)
  tokens=list(tokenize.generate_tokens(io.StringIO(body).readline))
  lines=body.splitlines(keepends=True)
  protected={i for t in tokens if t.type==tokenize.STRING for i in range(t.start[0],t.end[0]+1)}
  comments={t.start[0]:t.start[1] for t in tokens if t.type==tokenize.COMMENT}
  ind={};stack=0
  for t in tokens:
   if t.type==tokenize.INDENT:stack+=1
   elif t.type==tokenize.DEDENT:stack-=1
   elif t.type not in (tokenize.NL,tokenize.NEWLINE,tokenize.COMMENT,tokenize.ENDMARKER):
    ind.setdefault(t.start[0],stack)
  result=[]
  for i,l in enumerate(lines,1):
   if i in comments:l=l[:comments[i]]+'\n'
   if i not in protected:
    if not l.strip():continue
    l=l.rstrip()+'\n'
    if shrink_indent and i in ind:l=' '*ind[i]+l.lstrip(' \t')
   result.append(l)
  new=''.join(result)
  return head+new if astkey(new)==expected else src
 except (SyntaxError,tokenize.TokenError,IndentationError):return src
def encode(n):return json.dumps(n,ensure_ascii=True,separators=(',',':')).encode()
cells=[c for c in n['cells'] if c['cell_type']=='code']
hooks=[c for c in cells if c.get('id','').startswith('s1-hook-')]
orig=[c for c in ref['cells'] if c['cell_type']=='code']
assert len(cells)==len(orig) and len(hooks)==2
ordered=lambda seq:sorted(seq,key=lambda c:len(src(c)),reverse=True)
passes='A'
for c in ordered(cells):
 c['source']=strip_python_ast_exact(src(c))
 if len(encode(n))<960000:break
print('A',len(encode(n)))
stored={}
if len(encode(n))>=960000:
 passes+='B'
 audit=Path('work/exec169c-s1-hooks-readable');audit.mkdir(exist_ok=True)
 for c in hooks:
  s=src(c)
  (audit/(c['id']+'.py')).write_text(s,encoding='utf-8')
  packed=base64.b64encode(zlib.compress(s.encode(),9)).decode()
  c['source']=f"import zlib as _s1z, base64 as _s1b\nexec(_s1z.decompress(_s1b.b64decode({packed!r})))\n"
  stored[c['id']]=zlib.decompress(base64.b64decode(packed)).decode()
 print('AB',len(encode(n)))
if len(encode(n))>=960000:
 passes+='C'
 for c in ordered(c for c in cells if c not in hooks):
  new=strip_python_ast_exact(src(c),True)
  if len(new)<len(src(c)):c['source']=new
  if len(encode(n))<960000:break
 print('ABC',len(encode(n)))
for c,o in zip(cells,orig,strict=True):
 head,s=parts(src(c))
 compile(s,c.get('id','cell'),'exec')
 if c in hooks:s=stored.get(c['id'],s)
 assert head==parts(src(o))[0] and astkey(s)==astkey(parts(src(o))[1]),c.get('id')
 if c in hooks:
  symtable.symtable(s,c['id'],'exec')
  Path('work/exec169c-'+c['id']+'.py').write_text(s,encoding='utf-8')
  wanted={'before_hour','tail_rank','s1_fixture','r21_allowed','enabled','insert_r21','r21_fixture'}
  t=ast.Module(body=[f for f in ast.parse(s).body if isinstance(f,ast.FunctionDef) and f.name in wanted],type_ignores=[])
  scope=dict(math=math,fmean=statistics.fmean,pstdev=statistics.pstdev)
  exec(compile(t,'fixture','exec'),scope)
  scope['s1_fixture' if c==hooks[0] else 'r21_fixture']()
m=json.loads(p.with_name('kernel-metadata.json').read_text())
assert [len(m[k]) for k in ('competition_sources','dataset_sources','kernel_sources','model_sources')]==[1,26,2,0]
after=encode(n);p.write_bytes(after)
print(f'RESULT|before_bytes={len(raw)}|after_bytes={len(after)}|passes_used={passes}|upstream_ast_exact=True|selftest=PASS|mounts=1/26/2/0')
print('CLI_BYTES',len(json.dumps(n).encode()))
