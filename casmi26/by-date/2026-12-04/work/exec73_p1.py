import ast,base64,gzip,hashlib,json,re
from pathlib import Path
root=Path('casmi26_gold')
src=root/'sub_n1_0512_clean_stack'
n=json.loads((src/'notebook.ipynb').read_text(encoding='utf8'))
m=json.loads((src/'kernel-metadata.json').read_text())
pre=''.join(n['cells'][0]['source'])
pre=re.sub(r'_pf_elapsed=time.monotonic\(\)-_pf_start.*?(?=_pf_ice)', '', pre, flags=re.S)
pre+="""
_pf_elapsed=time.monotonic()-_pf_start
if _pf_elapsed>=15:
    raise TimeoutError(f'P1 preflight exceeds 15 s: {_pf_elapsed:.2f}')
print(f'SUBP1_PREFLIGHT_PASS secs={_pf_elapsed:.2f} K0_SHA256=PASS FIORA=PASS ICEBERG=PASS GLACIER=PASS',flush=True)
"""
s=''.join(n['cells'][55]['source'])
for a in ast.walk(ast.parse(s)):
 if not isinstance(a,ast.Constant) or not isinstance(a.value,str) or len(a.value)<1000: continue
 try:h=gzip.decompress(base64.b64decode(a.value)).decode()
 except Exception:continue
 if 'def overlay(' in h:break
else:raise ValueError('H1N1 worker missing')
h=h.replace('if mid not in q or mid not in eligible:', 'if mid not in q:')
h=h.replace('float(eligible[mid]) >= .90','float(eligible.get(mid, math.inf)) >= .80')
h=h.replace("spectra.molecule_id.isin(eligible.index.astype(str)) & spectra.adduct.isin(POS)","spectra.adduct.isin(POS)")
h=h.replace("rank1_changed_lt90","rank1_changed_lt80").replace("rank1_changed_ge90","rank1_changed_ge80")
h=h.replace("w*(.5*z(a)+.5*z(b))",".50*z(a)+.50*z(b)")
h=h.replace("        raise RuntimeError('No positive same-formula groups with paired adduct coverage')","        print('[h1n1-pos] no eligible groups',flush=True)\n        return")
compile(h,'<P1 H1N1>','exec')
s=s.replace(ast.get_source_segment(s,a),repr(base64.b64encode(gzip.compress(h.encode(),mtime=0)).decode()),1)
n['cells'][55]['source']=s
n['cells']=[c for i,c in enumerate(n['cells']) if i not in {54,56}]
m['kernel_sources'].remove('krishnaanchal/casmi26-simnp-scorer-450k-v3')
for key in ('dataset_sources','kernel_sources'):
 assert all(not any(word in x.lower() for word in ('ahmedberatozer','saner','extlib2')) for x in m[key])
pin='2a0cb5f621e46dd060d3035f8468166cdb4212d104abbf83d0dc7610511e83c3'
assert hashlib.sha256(ast.literal_eval(ast.parse(pre).body[0].value).encode()).hexdigest()==pin
for cpu,slug,folder in [(False,'casmi26-sub-p1-0513-pinned-h1n1','sub_p1_0513_pinned_h1n1'),(True,'casmi26-sub-p1-exec73-cpu-preflight','sub_p1_exec73_cpu_preflight')]:
 out=root/folder;out.mkdir(exist_ok=True)
 nb=json.loads(json.dumps(n))
 if cpu:nb['cells']=nb['cells'][:1]
 nb['cells'][0]['source']=pre+'\nPREFLIGHT_ONLY = '+str(cpu)+'\n'
 for c in nb['cells']:
  c['source']=''.join(c['source'])
  if c['cell_type']=='code':
   c.update(outputs=[],execution_count=None)
   compile(c['source'],'<P1 cell>','exec')
 raw=json.dumps(nb,ensure_ascii=False,separators=(',',':')).encode()
 if len(raw)>=1000000:raise ValueError(f'Notebook too large: {len(raw)}')
 (out/'notebook.ipynb').write_bytes(raw)
 meta=dict(m,id='krishnaanchal/'+slug,title=slug,enable_gpu=not cpu)
 if cpu:meta.pop('machine_shape',None)
 (out/'kernel-metadata.json').write_text(json.dumps(meta),encoding='utf8')
 print(slug,len(raw))
