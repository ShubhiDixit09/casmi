import ast,contextlib,io,json,tempfile
from pathlib import Path
p=Path('casmi26_gold/m76_q2_clean_ablation_gpu')
n=json.loads((p/'notebook.ipynb').read_text())
cells={c['id']:''.join(c['source']) for c in n['cells']}
env={}
exec(cells['primitives'],env)
tree=ast.parse(cells['capture'])
def select(*names):
    return ast.Module(body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in names],type_ignores=[])
class Frame:
    def __init__(self,rows):self.rows=rows
    def to_parquet(self,path,index):path.write_text(json.dumps(self.rows))
class Pandas:
    DataFrame=Frame
env['pd']=Pandas
env['RAW']=[]
with tempfile.TemporaryDirectory() as t:
    env['RAW_PATH']=Path(t)/'scores.parquet'
    exec(compile(select('add_raw','write_cache'),'capture fixture','exec'),env)
    for blind in (False,True):
        for view in ('all','positive'):
            for ch in env['NEURAL']:
                for s,v in [('a',0.),('b',2.),('c',-1.)]:
                    env['add_raw']('q',blind,view,ch,s,native=(-v if blind else v))
    env['write_cache']()
    data=json.loads(env['RAW_PATH'].read_text())
    assert data==env['RAW']
del env['RAW']
exec(cells['scorecard'],env)
buf=io.StringIO()
with contextlib.redirect_stdout(buf):
    env['score_arms']({'q':['a','b','c']},{'q':'b'},{'q':.65},{'q':.1},{'q':'Regime_C_neg'},{'q'},data,str,
                      lambda s:'F',lambda tail,*args,**kwargs:list(range(len(tail))))
log=buf.getvalue().splitlines()
assert len([l for l in log if l.startswith('M76_Q2_ABL|')])==15
assert any('ARM_3_SWAP_NO_ICEGL_tau0.30' in l and 'MRR25=1.000000' in l for l in log)
assert any('ARM_1_Q1_EXACT' in l and 'MRR25=0.500000' in l for l in log)
for name in ('ice_runner.py','gl_runner.py'):
    env['patch_v4g_runner'](Path('casmi26_gold/xray_0465/assets')/name)
env['patch_fiora_worker'](env['FIORA_SOURCE'])
assert 'ionization_mode.astype(str).str.lower().eq' not in cells['neural']
assert 'neural_input,neural_rankings' in cells['capture'] and 'Q2_RAW_CACHE_PASS' in cells['physics']
print('M76_Q2_ABL_ASSEMBLED_FIXTURE_PASS|scorecard_arms=15|simulated_cache=true')
