import ast,base64,gzip,json
from pathlib import Path
d=Path('casmi26_gold/sub_s2_0512_stage2_reranker')
p=d/'notebook.ipynb'
n=json.loads(p.read_text(encoding='utf8'))
s=''.join(n['cells'][55]['source'])
for node in ast.walk(ast.parse(s)):
    if not isinstance(node,ast.Constant) or not isinstance(node.value,str) or len(node.value)<1000:continue
    try: worker=gzip.decompress(base64.b64decode(node.value)).decode()
    except Exception:continue
    if 'eligible = evidence[evidence.processed]' in worker:break
else:raise ValueError('H1N1 worker not found')
needle="    eligible = evidence[evidence.processed].groupby('molecule_id').library_max.max()"
worker=worker.replace(needle,needle+"""
    direct = {str(q): float(v) for q,v in eligible.items() if math.isfinite(v)}
    receipt = WORK/'s2_direct_lib_sim.tmp'
    receipt.write_text(json.dumps(direct, allow_nan=False))
    receipt.replace(WORK/'s2_direct_lib_sim.json')
""",1)
compile(worker,'<h1n1>', 'exec')
s=s.replace(ast.get_source_segment(s,node),repr(base64.b64encode(gzip.compress(worker.encode(),mtime=0)).decode()),1)
compile(s,'<h1n1 cell>', 'exec')
n['cells'][55]['source']=s.splitlines(keepends=True)
runner='\n\n'.join((d/name).read_text(encoding='utf-8-sig') for name in (
    'stage2_raw_collector.py','stage2_parent_consensus.py','sub_s2_stage2.py'))
compile(runner,'_sub_s2_stage2.py','exec')
call='''
def s2_live_apply():
    work=Path('/kaggle/working')
    path=work/'_sub_s2_stage2.py'
    path.write_text(S2_RUNNER, encoding='utf-8')
    scope={'__name__':'_sub_s2_stage2'}
    exec(compile(path.read_text(encoding='utf-8'), str(path), 'exec'), scope)
    def mounted(slug, name):
        paths=[p for p in Path('/kaggle/input').rglob(name) if slug in p.parts]
        if len(paths)!=1:
            raise FileNotFoundError(f'Expected one {slug}/{name}: {paths}')
        return paths[0]
    mounts=(mounted('casmi26-vt0','vt_mass.npy').parent,
            mounted('casmi26-vtlp','vt_lp_e1.npy'),
            mounted('casmi26-vtpid','vt_pid.npy'),
            mounted('casmi26-attributed-v4g-reproduction-assets','pool_meta.parquet'),
            mounted('enveda-casmi26-molecule-id-mass-spectra','train.parquet'))
    scope['run_stage2'](work,bundle,mounts,set(),NB_T0,_vt_rerun)

try:
    s2_live_apply()
except Exception as error:
    if not _vt_rerun:
        raise
    print(f'[s2] keeping N1 rankings: {error}',flush=True)
'''
# Kaggle may retain the competition slug's original case on older mounts.
call=call.replace('slug in p.parts','slug.casefold() in {part.casefold() for part in p.parts}')
s='S2_RUNNER = '+repr(runner)+'\n'+call
compile(s,'<stage2 cell>', 'exec')
n['cells'][57]['source']=s.splitlines(keepends=True)
p.write_text(json.dumps(n,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
print('S2_LIVE_WIRING_SYNTAX_PASS')
