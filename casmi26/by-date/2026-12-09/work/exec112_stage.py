import ast,base64,builtins,hashlib,json,symtable,zlib
from pathlib import Path
root=Path('casmi26_gold')
src=root/'sub_q1_6scorer_fioraneg'
out=root/'sub_q2_0516_allpol_fioraent'
out.mkdir(exist_ok=True)
nb=json.loads((src/'notebook.ipynb').read_text(encoding='utf-8-sig'))
def get(i):return ''.join(nb['cells'][i]['source'])
def set_cell(i,s):
    nb['cells'][i]['source']=s.splitlines(keepends=True)
    nb['cells'][i]['outputs']=[]
    nb['cells'][i]['execution_count']=None
def replace(s,a,b):
    if s.count(a)!=1:raise ValueError(a[:140])
    return s.replace(a,b,1)
def literal(s,name):
    return next(ast.literal_eval(a.value) for a in ast.parse(s).body
                if isinstance(a,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in a.targets))
def check(s,name,extra=()):
    compile(ast.parse(s),name,'exec')
    table=symtable.symtable(s,name,'exec')
    known=set(dir(builtins))|{'__name__','__file__','__package__','__doc__'}|set(extra)
    known.update(x.get_name() for x in table.get_symbols() if x.is_assigned() or x.is_imported() or x.is_namespace())
    def errors(t):
        names={(t.get_name(),x.get_name()) for x in t.get_symbols() if x.is_referenced() and x.is_global() and x.get_name() not in known}
        for c in t.get_children():names|=errors(c)
        return names
    missing=errors(table)
    if missing:raise ValueError((name,sorted(missing)))

frozen=literal(get(6),'FROZEN_B64')
assert hashlib.sha256(frozen.encode()).hexdigest()=='2a0cb5f621e46dd060d3035f8468166cdb4212d104abbf83d0dc7610511e83c3'
v=get(31)
worker=Path('work/exec112-fiora-worker.py').read_text(encoding='utf-8')
patched=replace(worker,"mo.append(score_pair((r['mz'],r['it']),p)[0])","mo.append(score_pair((r['mz'],r['it']),p)[1])  # FIORA spectral entropy")
# Replace only the exact worker source literal, preserving every other VT payload.
node=next(a for a in ast.walk(ast.parse(v)) if isinstance(a,ast.Constant) and a.value==worker)
vl=v.splitlines(keepends=True)
def byte_index(lines,line,column):
    return sum(len(x.encode()) for x in lines[:line-1])+column
lo=byte_index(vl,node.lineno,node.col_offset); hi=byte_index(vl,node.end_lineno,node.end_col_offset)
v=(v.encode()[:lo]+repr(patched).encode()+v.encode()[hi:]).decode()
set_cell(31,v)
predictor=literal(patched,'SOURCE')
check(predictor,'embedded-fiora-predictor')
assert 'class FioraSpectrumPredictor' in predictor
check(patched,'fiora-worker',('FioraSpectrumPredictor',))
s=get(32)
encoded=literal(s,'_Q1_FUSION_Z')
fusion=zlib.decompress(base64.b64decode(encoded)).decode()
a=fusion.index('        _positive_ids=')
b=fusion.index('        @_ig_lru',a)
fusion=fusion[:a]+fusion[b:]
fusion=replace(fusion,'if len(_cands) >= 2 and _mid in _positive_ids:','if len(_cands) >= 2:')
fusion=replace(fusion,"_TAG = 'subq1_6scorer'","_TAG = 'subq2_allpol_fioraent'\nENABLE_UNANIMOUS_SWAP = False\nSWAP_TAU = 0.30\nSWAP_SIM_SHIELD = 0.80")
helper=(root/'m76_q2_clean_ablation_gpu/replay.py').read_text(encoding='utf-8-sig')
helper=helper[:helper.index('def reciprocal(')]
used=[]
for fn in ast.parse(helper).body:
    if isinstance(fn,ast.FunctionDef) and fn.name in ('standardize','unanimous_swap'):
        used.append(ast.get_source_segment(helper,fn))
swap_src="from math import isfinite\nfrom statistics import fmean, pstdev\nNEURAL=('v10','v9','v7_crossphys','v11')\nPHYSICS=('iceberg','glacier')\n"+'\n\n'.join(used)+'\n'
fusion=fusion.replace('def _run_e143():',swap_src+'\ndef _run_e143():',1)
old="""            if not (_has_i and _has_g and all(any(v is not None and _ig_math.isfinite(v) for v in channel.values()) for channel in (_v10d,_v9d,_cd,_v11d))):
                _new_preds.append(_sep.join(_cands))
                continue
            _sdicts=[_id,_gd,_v10d,_v9d,_cd,_v11d]
            _lams=[.25,.25,.22,.10,.10,.08]
            _audit['n_pos_fused']+=1"""
new="""            _neural=(_v10d,_v9d,_cd,_v11d)
            if _mid in _lib_protected_mids or not all(any(v is not None and _ig_math.isfinite(v) for v in channel.values()) for channel in _neural):
                _new_preds.append(_sep.join(_cands))
                continue
            if _has_i and _has_g:
                _sdicts=[_id,_gd,*_neural]
                _lams=[.25,.25,.22,.10,.10,.08]
            elif _has_i or _has_g:
                _sdicts=[_id if _has_i else _gd,*_neural]
                _lams=[.34,.26,.14,.14,.12]
            else:
                _sdicts=list(_neural)
                _lams=[.48,.22,.16,.14]
            _audit['n_pos_fused' if any(str(r.ionization_mode).lower()=='positive' for r in _qrows.get(_mid,[])) else 'n_neg_fused']+=1"""
fusion=replace(fusion,old,new)
fusion=replace(fusion,"        _lm = {}","        _lm = {}\n        _direct_lib_sim = {}")
fusion=replace(fusion,"            _evdf = _ig_pd.read_parquet(_evp, columns=['molecule_id', 'library_max'])","            _evdf = _ig_pd.read_parquet(_evp, columns=['molecule_id', 'library_max', 'processed'])\n            _direct_lib_sim = {str(k):float(v) for k,v in _evdf.loc[_evdf.processed].groupby('molecule_id').library_max.max().items()}")
fusion=replace(fusion,"        _fc_cands_by_mid=_all_cands_by_mid","""        from rdkit.Chem.MolStandardize import rdMolStandardize
        _swap_taut=rdMolStandardize.TautomerEnumerator()
        @_ig_lru(maxsize=None)
        def _swap_key(smiles):
            m=_ig_Chem.MolFromSmiles(smiles)
            return _ig_Chem.MolToInchiKey(_swap_taut.Canonicalize(m))[:14] or None if m is not None else None
        _fc_cands_by_mid=_all_cands_by_mid""")
fusion=replace(fusion,"            assert len(_reord) == len(_top25)", """            if ENABLE_UNANIMOUS_SWAP:
                _channel_map=dict(zip(NEURAL,_neural))
                _channel_map.update(iceberg=_id,glacier=_gd)
                _sim=_direct_lib_sim.get(_mid)
                _reord=unanimous_swap(_reord,_channel_map,None if _sim is None or _sim>=SWAP_SIM_SHIELD else _sim,
                                       SWAP_TAU,_swap_key,lambda sm:_identify(sm)[1] or None,allow_physics=True)
            assert len(_reord) == len(_top25)""")
fusion=replace(fusion,"        _audit['negative_only_modified']=int((_out_df.loc[~_out_df.molecule_id.isin(_positive_ids),_col]!=_sub_orig.loc[~_sub_orig.molecule_id.isin(_positive_ids),_col]).sum())\n        if _audit['negative_only_modified'] or _audit['rank1_flips']:raise RuntimeError('Q1 protected row changed')","        if not ENABLE_UNANIMOUS_SWAP and _audit['rank1_flips']:raise RuntimeError('Q2 rank 1 changed with swap disabled')")
# When ICE/GL have no same-formula work, neural KEEP1 can still act on eligible lists.
fusion=replace(fusion,"            if _mid not in _ice_cands_by_mid or len(_cands) < 2:","            if len(_cands) < 2:")
fusion=replace(fusion,"            _fms = _fms_by_mid.get(_mid, [''] * len(_top25))","            _fms = _fms_by_mid.get(_mid, [''] * len(_top25))")
check(fusion,'q2-fusion',('_q1_mounts','_q1_physics','_q1_global_start','_q1_peak_vram'))
set_cell(32,replace(s,encoded,base64.b64encode(zlib.compress(fusion.encode(),9)).decode()))
assert literal(get(6),'FROZEN_B64')==frozen
for i,c in enumerate(nb['cells']):
    if c['cell_type']=='code':compile(ast.parse(get(i)),f'cell{i}','exec')
m=json.loads((src/'kernel-metadata.json').read_text())
assert [len(m[k]) for k in ('competition_sources','dataset_sources','kernel_sources')]==[1,21,2]
assert not any(any(t in x.lower() for t in ('analog_ranker3','lotus')) for x in m['dataset_sources'])
m.update(id='krishnaanchal/casmi26-sub-q2-0516-allpol-fioraent',title='casmi26-sub-q2-0516-allpol-fioraent')
(out/'notebook.ipynb').write_text(json.dumps(nb,indent=1,ensure_ascii=False),encoding='utf-8')
(out/'kernel-metadata.json').write_text(json.dumps(m,indent=2))
print('SUBQ2_STAGE_AST_PASS|undefined=0|k0_sha=PASS|allpol=True|fiora_entropy=True|sparse_wt=False')


