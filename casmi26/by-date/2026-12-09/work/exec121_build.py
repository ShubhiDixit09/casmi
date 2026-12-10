import ast
import base64
import gzip
import json
from pathlib import Path

import duckdb
from pyflakes.api import check
from pyflakes.reporter import Reporter
from io import StringIO


def literal(src,name):
    return next(ast.literal_eval(t.value) for t in ast.parse(src).body
                if isinstance(t,ast.Assign) and any(isinstance(k,ast.Name) and k.id==name for k in t.targets))


m76=json.loads(Path('casmi26_gold/m76_live_k0_150_v3/notebook.ipynb').read_text(encoding='utf8'))
k2=json.loads(gzip.decompress(base64.b64decode(literal(''.join(m76['cells'][2]['source']),'REPLAY_PAYLOAD'))))['K2'][0]
rule=literal(k2,'VT_RULE')
vt_source=base64.b64decode(literal(k2,'_VT_FILES')['vt_core.py']).decode()
merge=next(t for t in ast.parse(vt_source).body if isinstance(t,ast.FunctionDef) and t.name=='merge')
merge_source=ast.get_source_segment(vt_source,merge)
assert rule['kmax']==1 and rule['fill']==[3,8] and rule['strat']=='notrestpos'
benchmark=[r[0] for r in duckdb.sql("select distinct molecule from 'work/m04-assets/panel.parquet' order by molecule").fetchall()]
assert len(benchmark)==250
np_ids=[r[0] for r in duckdb.sql("""
select query_id from 'work/exec121-m76/backtest_k0_frozen/ground_truth.parquet'
where key in (select key from 'work/m06/coverage/pool_meta.parquet' where src>=2)
order by query_id
""").fetchall()]
assert len(np_ids)==123
v7=json.loads(next(Path('work/exec107-remote').glob('*.ipynb')).read_text(encoding='utf8'))
source=''.join(v7['cells'][0]['source'])
head,index_rest=source.split('index_started=time.monotonic()',1)
index_body= 'index_started=time.monotonic()'+index_rest.split('rng=np.random.default_rng(92)',1)[0]
assert 'signal.alarm(max(1,SESSION_CAP-int(time.monotonic()-START)))' in index_body
guard='''import signal
import time
def session_guard(*_):
    raise SystemExit('PREVT_SESSION_GUARD|cap_s=5400')
signal.signal(signal.SIGALRM,session_guard)
signal.alarm(5400)
'''
head=head.replace("SESSION_CAP=12600","SESSION_CAP=5400").replace('3.5h_hard_limit','90m_hard_limit')
head=head.replace("wheels=list(Path(root).rglob('rdkit-2026.3.3-cp313-cp313-manylinux*.whl'))",
                  "wheels=[p for p in Path(root).rglob('rdkit-2026.3.3-cp313-cp313-manylinux*.whl') if 'rdkit-2026-3-3-wheel' in p.parts]")
helper=Path('work/exec121_replay.py').read_text(encoding='utf8').replace('import ast\n','')
prepare=source[source.index('def prepare(frame):'):source.index('\nspecs={q:prepare')]
blind=source[source.index('def blind_specs(q,ss):'):source.index('\npred={}',source.index('def blind_specs(q,ss):'))]
blind=blind.replace('def blind_specs(q,ss):','def blind_specs(q,ss,donor_peers):')
gates=f"""
benchmark={benchmark!r}
np_ids={np_ids!r}
rule={rule!r}
audit_panel(pq.ParquetFile(TRAIN),benchmark,hold,aliases)
panel=pd.read_parquet(cache/'ground_truth.parquet').set_index('query_id',verify_integrity=True)
test=pd.read_parquet(cache/'test.parquet')
gate=parity(cache,panel,test,merge,rule)
files=sorted(Path(root).rglob('analog_ranker_clean.txt'))
if len(files)!=1:raise RuntimeError(f'Expected V7 model, got {{files}}')
pin='b47754ccc548d0112f14c19a7099b198151e82df9389103576c804fe520bf287'
if hashlib.sha256(files[0].read_bytes()).hexdigest()!=pin:raise RuntimeError('V7 SHA mismatch')
model=lgb.Booster(model_file=str(files[0]))
if model.feature_name()!=list(core.FEATS):raise RuntimeError('V7 feature order mismatch')
direct=json.loads((cache/'direct_lib_sim.json').read_text())
"""
tail="""
if (len(keys),len(lib.prec))!=(266945,406981):
    raise RuntimeError(f'V7 index parity failed: {len(keys)}/{len(lib.prec)}')
post_index(panel,test,direct,gate,merge,rule,model,np_ids)
"""
code='\n'.join((guard,head,merge_source,prepare,blind,helper,gates,index_body,tail))
compile(code,'exec121','exec')
diagnostics=StringIO()
check(code,'exec121',Reporter(diagnostics,diagnostics))
bad=[l for l in diagnostics.getvalue().splitlines() if 'undefined name' in l or 'invalid syntax' in l]
if bad:raise RuntimeError('\n'.join(bad))
assert code.index('gate=parity')<code.index('index_started=time.monotonic()')
for name in ('analog_core.py','analog_gen.py','frag_rescore.py'):
    for node in ast.walk(ast.parse(head)):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='write_text':
            path=node.func.value
            if isinstance(path,ast.BinOp) and isinstance(path.right,ast.Constant) and path.right.value==name:
                compile(ast.literal_eval(node.args[0]),name,'exec')
dest=Path('casmi26_gold/prevt_analog_and_np234_cpu')
dest.mkdir(exist_ok=True)
nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),
        cells=[dict(id='exec121-replay',cell_type='code',metadata={},outputs=[],execution_count=None,source=code.splitlines(keepends=True))])
(dest/'notebook.ipynb').write_text(json.dumps(nb,indent=1),encoding='utf8')
slug='casmi26-prevt-analog-and-np234-cpu'
meta=dict(id='krishnaanchal/'+slug,title=slug,code_file='notebook.ipynb',language='python',kernel_type='notebook',
          is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=False,
          competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],
          dataset_sources=['metric/rdkit-2026-3-3-wheel'],
          kernel_sources=['krishnaanchal/casmi26-m76-live-k0-150-v3','krishnaanchal/casmi26-analog-n12-clean-refit'])
(dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
print('PREVT_ANALOG_AST_PASS|undefined=0|explicit_rdkit=True|sha_pin=b47754cc|gate0_before_index=True')
