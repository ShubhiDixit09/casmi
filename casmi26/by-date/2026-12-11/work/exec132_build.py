import ast, base64, builtins, hashlib, json, math, symtable, zlib
from pathlib import Path
from statistics import fmean, pstdev

root = Path('casmi26_gold')
target = root / 'sub_q5_q4_shield90'
path = target / 'notebook.ipynb'
nb = json.loads(path.read_text(encoding='utf-8'))
original_cells = nb['cells'].copy()

def literal(source, name):
    return next(ast.literal_eval(n.value) for n in ast.parse(source).body
                if isinstance(n, ast.Assign)
                and any(getattr(t, 'id', '') == name for t in n.targets))

def cell(i):
    return ''.join(nb['cells'][i]['source'])

outer = cell(32)
old_encoded = literal(outer, '_Q1_FUSION_Z')
original = zlib.decompress(base64.b64decode(old_encoded)).decode()
source = original

def replace(old, new):
    global source
    assert source.count(old) == 1, old
    source = source.replace(old, new, 1)

replace('MSAGG_SHIELD = 0.9\n', 'MSAGG_SHIELD = 0.9\nDISPATCH_SHIELD = MSAGG_SHIELD\n')
replace('def _q3_rank(', '''def _q5_dispatch(sim):
    return sim is not None and isfinite(sim) and sim < DISPATCH_SHIELD


def _q3_rank(''')
replace('    if sim is None or not isfinite(sim) or sim>=MSAGG_SHIELD or len(order)<2:return order',
        '    if not _q5_dispatch(sim) or len(order)<2:return order')
replace("""    if _q3_stack(order,data,.85,form,str,True,ENABLE_UNANIMOUS_SWAP,MSAGG_FORM_W,{})==order:
        raise RuntimeError('Q5 .85 fixture failed to reorder')
    if any(_q3_stack(order,data,sim,form,str,True,ENABLE_UNANIMOUS_SWAP,MSAGG_FORM_W,{})!=order for sim in (.90,None)):
        raise RuntimeError('Q5 shield fixture failed')
    print('SUBQ5_UNLOCKED_SELFTEST_PASS|shield=0.90',flush=True)""",
"""    if not _q5_dispatch(.85):
        raise RuntimeError('Q5 .85 fixture failed scorer dispatch')
    if _q3_rank(order,data,.85,form,MSAGG_FORM_W,{},True)==order:
        raise RuntimeError('Q5 .85 fixture failed to reorder')
    if _q3_stack(order,data,.85,form,str,True,ENABLE_UNANIMOUS_SWAP,MSAGG_FORM_W,{})==order:
        raise RuntimeError('Q5 .85 fixture failed the full stack')
    for sim in (.90, .95, None, float('nan'), float('inf'), float('-inf')):
        if _q5_dispatch(sim) or _q3_stack(order,data,sim,form,str,True,ENABLE_UNANIMOUS_SWAP,MSAGG_FORM_W,{})!=order:
            raise RuntimeError(f'Q5 shield fixture failed for {sim!r}')
    print(f'SUBQ5_UNLOCKED_SELFTEST_PASS|shield={MSAGG_SHIELD:.2f}|dispatch={DISPATCH_SHIELD:.2f}',flush=True)""")
replace('            if len(_cands) >= 2:\n                _top25_by_mid', '            if len(_cands) >= 2 and _q5_dispatch(_direct_lib_sim.get(_mid)):\n                _top25_by_mid')
replace("""        if MSAGG_WEIGHTS:
            from _fiora_neg_driver import run_scores
            _req={q:cs for q,cs in _top25_by_mid.items() if _direct_lib_sim.get(q,1.)<MSAGG_SHIELD}""",
"""        if MSAGG_WEIGHTS and _top25_by_mid:
            from _fiora_neg_driver import run_scores
            _req = _top25_by_mid""")
replace("""            if len(_cands) < 2:
                _new_preds.append(_sep.join(_cands)); continue""",
"""            if _mid not in _top25_by_mid:
                _new_preds.append(getattr(_row, _col))
                continue""")
replace("""            if _mid in _lib_protected_mids or not all(any(v is not None and _ig_math.isfinite(v) for v in channel.values()) for channel in _neural):
                _new_preds.append(_sep.join(_cands))
                continue""",
"""            _legacy_keep1 = _mid not in _lib_protected_mids and all(
                any(v is not None and _ig_math.isfinite(v) for v in channel.values()) for channel in _neural
            )""")
replace("            _audit['n_pos_fused' if any(str(r.ionization_mode).lower()=='positive' for r in _qrows.get(_mid,[])) else 'n_neg_fused']+=1\n",
        "            if _legacy_keep1:\n                _audit['n_pos_fused' if any(str(r.ionization_mode).lower()=='positive' for r in _qrows.get(_mid,[])) else 'n_neg_fused']+=1\n")
replace('            if len(_top25) > 2:', '            if _legacy_keep1 and len(_top25) > 2:')
replace("            if _direct_lib_sim.get(_mid,1.)>=MSAGG_SHIELD and _reord[0]!=_top25[0]:\n                raise RuntimeError('Q3 shield violation')\n", '')

def check_symbols(code, external):
    table = symtable.symtable(code, 'q5-overlay', 'exec')
    known = set(dir(builtins)) | external
    known.update(s.get_name() for s in table.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace())
    def missing(scope):
        return {s.get_name() for s in scope.get_symbols() if s.is_referenced() and s.is_global() and s.get_name() not in known}.union(
            *(missing(child) for child in scope.get_children()))
    assert not missing(table), missing(table)

check_symbols(source, {'__name__','__file__','_q1_mounts','_q1_physics','_q1_global_start','_q1_peak_vram'})
compile(source, 'q5-overlay', 'exec')
config = ('NEURAL','MSAGG_WEIGHTS','MSAGG_NEG_WEIGHTS','MSAGG_ALPHA','MSAGG_FORM_W',
          'MSAGG_SHIELD','ENABLE_UNANIMOUS_SWAP','SWAP_SIM_SHIELD','SWAP_TAU','_LIB_GUARD')
values = {name: literal(source, name) for name in config}
assert all(value == literal(original, name) for name, value in values.items())
assert (values['MSAGG_SHIELD'],values['MSAGG_ALPHA'],values['MSAGG_FORM_W'],values['ENABLE_UNANIMOUS_SWAP']) == (.90,2.,.30,False)
assert original.count('submission_pre_e160.csv') == source.count('submission_pre_e160.csv') == 1
assert '1/_ig_math.sqrt(i+1)' in source
tree = ast.parse(source)
fixture_names = {'standardize','_q5_dispatch','_q3_rank','_q3_stack','_q4_selftest'}
functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in fixture_names]
dispatch_assignment = next(n for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == 'DISPATCH_SHIELD')
scope = {**values,'_ig_math':math,'isfinite':math.isfinite,'fmean':fmean,'pstdev':pstdev}
exec(compile(ast.Module(body=[dispatch_assignment,*functions], type_ignores=[]), 'q5-fixture', 'exec'), scope)
scope['_q4_selftest']()
runner = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_run_e143')
assert not any(isinstance(n,ast.Constant) and n.value == .80 for n in ast.walk(runner))
assert hashlib.sha256(literal(cell(6),'FROZEN_B64').encode()).hexdigest() == '2a0cb5f621e46dd060d3035f8468166cdb4212d104abbf83d0dc7610511e83c3'
encoded = base64.b64encode(zlib.compress(source.encode(),9)).decode()
nb['cells'][32] = {**nb['cells'][32],'source':outer.replace(old_encoded,encoded,1).splitlines(keepends=True)}
assert all(before == after for i,(before,after) in enumerate(zip(original_cells,nb['cells'])) if i != 32)
for i,code in enumerate(nb['cells']):
    if code['cell_type'] == 'code':
        compile(cell(i), f'q5-cell-{i}', 'exec')
kernel = nb['metadata']['kernelspec']
assert kernel['name']=='python3' and kernel['language']=='python'
metadata = json.loads((target/'kernel-metadata.json').read_text())
q4_meta = json.loads((root/'sub_q4_timstof_sqrt_msagg'/'kernel-metadata.json').read_text())
mounts = ('competition_sources','dataset_sources','kernel_sources')
assert [len(metadata[key]) for key in mounts] == [1,21,2]
assert all(metadata[key] == q4_meta[key] for key in (*mounts,'model_sources'))
assert metadata['enable_gpu'] is True and metadata['enable_internet'] is False
assert metadata['machine_shape'] == 'NvidiaTeslaT4'
path.write_text(json.dumps(nb,indent=1,ensure_ascii=False),encoding='utf-8')
print('SUBQ5_PUSH_AST_PASS|undefined=0|k0_sha=PASS|shield=0.90|dispatch=0.90|hardcoded80=removed|swap=False|fallback_intact=True')

