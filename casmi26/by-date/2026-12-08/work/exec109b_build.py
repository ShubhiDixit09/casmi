import ast,builtins,json,symtable
from pathlib import Path
root=Path('casmi26_gold')
d=root/'m76_q2_clean_ablation_gpu'
w=Path('work')
def get(p):
    return p.read_text(encoding='utf-8-sig')
pre=get(w/'exec90_pre.py')
pre='\n'.join(l for l in pre.splitlines() if 'vt_pid.npy' not in l and '_q1_original_pin' not in l)
pre=pre.replace('SUBQ1_PREFLIGHT_PASS|bundles=5|checkpoints=7|ICEBERG=PASS|GLACIER=PASS|FIORA=PASS|secs=', 'Q2_ABLATION_PREFLIGHT_PASS|bundles=5|neural_files=7|ICEBERG=PASS|GLACIER=PASS|FIORA=PASS|secs=')
pre=pre.replace("        if _asset.suffix=='.py':compile(_asset.read_bytes(),str(_asset),'exec')","        if _asset.suffix=='.py':compile(_asset.read_bytes(),str(_asset),'exec')\n        if _asset.suffix=='.pt':print(f'Q2_NEURAL_SHA256|bundle={_bundle}|file={_rel}|sha256={_pf_digest(_asset)}',flush=True)")
wheel_setup="wheel=_pf_file(_pf_mount('metric','rdkit-2026-3-3-wheel','datasets'),\n               'rdkit-2026.3.3-cp313-cp313-manylinux_2_28_x86_64.whl')\nsubprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps',str(wheel)],check=True,timeout=90)\n"+"""from rdkit import rdBase
if rdBase.rdkitVersion!='2026.03.3':
    raise RuntimeError(rdBase.rdkitVersion)
print(f'Q2_RDKIT_PASS|version={rdBase.rdkitVersion}',flush=True)
"""
pre=pre.replace("print(f'Q2_ABLATION_PREFLIGHT_PASS",wheel_setup+"print(f'Q2_ABLATION_PREFLIGHT_PASS",1)
src=get(w/'exec90_q1_fusion.py')
prefix=src[:src.index('def _run_e143():')]
a=src.index('        # 1. Resolve checkpoints')
b=src.index('        _comp = globals()',a)
c=src.index("        _dev = 'cuda'",b)
e=src.index('        _fc_cands_by_mid=',c)
body=src[a:b]+'''        def _identify(smi):
            mol=_ig_Chem.MolFromSmiles(smi) if smi else None
            return (_ig_Chem.MolToInchiKey(mol)[:14],_ig_rdmd.CalcMolFormula(mol)) if mol is not None else ('','')
        _test_df=frame
        _top25_by_mid={q:candidates for q,candidates in rankings.items() if len(candidates)>=2}
        _qrows={}
        for row in _test_df.itertuples(index=False):
            _qrows.setdefault(str(row.molecule_id),[]).append(row)
'''+src[c:e]
capture=prefix+'''\ndef capture_neural(frame,rankings):
    _audit={}
    try:
'''+body+'''        return dict(v10=_v10_out,v9=_v9_out,v7_crossphys=_cp_out,v11=_v11_out)
    finally:
        print(f'Q2_NEURAL_STAGE_TIMING|{_ig_json.dumps(_audit,sort_keys=True)}',flush=True)
'''
capture='from collections import Counter\n'+capture
physics=get(d/'physics_capture.py')+'\nFIORA_SOURCE='+repr(get(w/'exec109-fiora-source.py'))+'\n'
parts=[('preflight',pre),('primitives',get(d/'replay.py')+'\n'+physics),
       ('neural',capture),('capture',get(d/'capture.py')),('physics',get(d/'physics_job.py')),
       ('scorecard',get(d/'scorecard.py'))]
# The outer watchdog starts before mount verification or model imports.
parts[0]=(parts[0][0],'''import signal, time
Q2_SESSION_START=time.monotonic()
def q2_hard_stop(*_):
    raise SystemExit('M76 Q2 3-hour session guard')
signal.signal(signal.SIGALRM,q2_hard_stop)
signal.alarm(10800)
'''+parts[0][1])
parts[3]=(parts[3][0],parts[3][1].replace('START=time.monotonic()','START=Q2_SESSION_START').replace('signal.alarm(10800)','signal.alarm(max(1,int(LIMIT-time.monotonic())))'))
def cell(name,s):
    compile(ast.parse(s),name,'exec')
    return dict(cell_type='code',source=s.splitlines(keepends=True),metadata={},outputs=[],execution_count=None,id=name)
nb=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},cells=[cell(*p) for p in parts])
full='\n\n'.join(s for _,s in parts)
root_scope=symtable.symtable(full,'notebook','exec')
known=set(dir(builtins))|{'__name__','__file__','__package__','__doc__'}
known.update(x.get_name() for x in root_scope.get_symbols() if x.is_assigned() or x.is_imported() or x.is_namespace())
def unknown(t):
    result={(t.get_name(),x.get_name()) for x in t.get_symbols() if x.is_referenced() and x.is_global() and x.get_name() not in known}
    for child in t.get_children():result|=unknown(child)
    return result
errors=unknown(root_scope)
if errors:raise ValueError(sorted(errors))
script='casmi26-m76-q2-clean-ablation-gpu'
base=json.loads(get(root/'sub_q1_6scorer_fioraneg/kernel-metadata.json'))
base.update(id='krishnaanchal/'+script,title=script,competition_sources=[],kernel_sources=['krishnaanchal/casmi26-m76-live-k0-150-v3','krishnaanchal/casmi26-fiora-timstof-ft'])
base['dataset_sources']=[x for x in base['dataset_sources'] if x.startswith('jnliang/') or x.endswith(('rdkit-2026-3-3-wheel','casmi26-fiora-runtime-mount','casmi26-attributed-v4g-reproduction-assets'))]
base['machine_shape']='NvidiaTeslaT4'
assert len(base['dataset_sources'])==8 and base['enable_gpu'] and not base['enable_internet']
(d/'notebook.ipynb').write_text(json.dumps(nb,indent=1)+'\n')
(d/'kernel-metadata.json').write_text(json.dumps(base,indent=2)+'\n')
print('M76_Q2_ABL_AST_PASS|undefined=0')

