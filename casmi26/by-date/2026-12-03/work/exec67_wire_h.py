import ast,base64,gzip,json
from pathlib import Path
d=Path('casmi26_gold/sub_s2_0512_stage2_reranker')
p=d/'notebook.ipynb'
nb=json.loads(p.read_text(encoding='utf8'))
s=''.join(nb['cells'][55]['source'])
worker=Path('work/exec67_h_worker.py').read_text(encoding='utf8')
old=worker
helper=(d/'stage2_physics_capture.py').read_text(encoding='utf-8-sig').replace('    from inspect import getsource\n','').replace('ast.get_source_segment(source, definitions[name])',"ast.get_source_segment(source, definitions[name])").replace('getsource(pair_score)',"CAPTURE_PAIR").replace('getsource(summarize_raw)',"CAPTURE_SUMMARY")
t=ast.parse(helper)
values={a.name:ast.get_source_segment(helper,a) for a in t.body if isinstance(a,ast.FunctionDef)}
helper=helper.replace('CAPTURE_PAIR',repr(values['pair_score'])).replace('CAPTURE_SUMMARY',repr(values['summarize_raw']))
worker=worker.replace('def launch_model(',helper+'\n\ndef launch_model(',1)
worker=worker.replace("    args=[sys.executable,str(runner)","    patched=WORK/f's2_{kind}_capture_runner.py'\n    patched.write_text(add_raw_capture(Path(runner).read_text()))\n    args=[sys.executable,str(patched)",1)
worker=worker.replace("    sys.path.insert(0,str(ice))\n    import fuse as ice_fuse\n",'',1)
start=worker.index('    a = ice_fuse.run_ice')
end=worker.index('    gl_budget',start)
worker=worker[:start]+"    a,_ = launch_model('ice',ice,ice/'ice_runner.py',requests_ice,site,ice/'wheels',ice_budget)\n"+worker[end:]
target="    cache = WORK/'s2_h1n1_cosines.json'"
worker=worker.replace(target,"    for kind in ('ice','gl'):\n        raw=WORK/f'{kind}_out.json.raw.json'\n        if not raw.is_file():\n            raise FileNotFoundError(f'Missing Stage 2 capture: {raw}')\n"+target)
compile(worker,'<H1N1 worker>','exec')
for a in ast.walk(ast.parse(s)):
    if not isinstance(a,ast.Constant) or not isinstance(a.value,str) or len(a.value)<1000:continue
    try: v=gzip.decompress(base64.b64decode(a.value)).decode()
    except Exception:continue
    if v==old:break
else:raise ValueError('No H1N1 worker found')
s=s.replace(ast.get_source_segment(s,a),repr(base64.b64encode(gzip.compress(worker.encode(),mtime=0)).decode()),1)
compile(s,'<H1N1 cell>','exec')
nb['cells'][55]['source']=s.splitlines(keepends=True)
p.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
print('ICE_GL_EMBEDDED_CAPTURE_COMPILE_PASS')
