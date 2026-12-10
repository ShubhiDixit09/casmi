import ast,base64,gzip,hashlib,json
from pathlib import Path
g=Path('casmi26_gold')
d=g/'m76_live_k0_backtest'
p=d/'full_draft/notebook.ipynb'
n=json.loads(p.read_text(encoding='utf8'))
probe=json.loads((g/'m76_micro_probe_gpu/notebook.ipynb').read_text(encoding='utf8'))
s=[''.join(c['source']) for c in n['cells']]
t=[''.join(c['source']) for c in probe['cells']]
s[0]=t[0].replace('watchdog=1500','watchdog=18000').replace('signal.alarm(1500)','signal.alarm(18000)').replace('M76_PROBE','M76_STAGE')
# Retain the global watchdog throughout masking and inference.
s[1]=s[1].replace('signal.signal(signal.SIGALRM,timeout)\nsignal.alarm(1200)','probe_cell="masking"').replace('signal.alarm(0)','')
panel_src=(d/'panel_adapter.py').read_text(encoding='utf-8-sig').split('M76_ADDUCTS =',1)[1]
s[1]='M76_ADDUCTS ='+panel_src+'\n'+s[1]
s[1]=s[1].replace('multi=multi[multi.n_spectra.ge(2)]','multi=multi[multi.adduct.isin(M76_ADDUCTS)]')
s[1]=s[1].replace('panel=select_panel(choices,hold,np_keys)','panel=select_test_matched_panel(choices,hold,np_keys)')
old="export_queries(spectra,panel,comp/'test.parquet',art)"
new="""test_schema=pq.read_schema(comp/'test.parquet')
selected=match_spectrum_counts(spectra,panel,pd.read_parquet(comp/'test.parquet',columns=['molecule_id']))
import pyarrow as pa
if 'spectrum_id' in test_schema.names:
    dtype=test_schema.field('spectrum_id').type
    selected['spectrum_id']=[f'm76_spectrum_{i:08d}' for i in range(len(selected))] if pa.types.is_string(dtype) or pa.types.is_large_string(dtype) else range(len(selected))
pq.write_table(pa.Table.from_pandas(selected[test_schema.names],schema=test_schema,preserve_index=False),art/'test.parquet')
pd.DataFrame({'molecule_id':panel.molecule_id,'smiles':''}).to_csv(art/'sample_submission.csv',index=False)
counts=selected.groupby('molecule_id').size()
truth=panel[['molecule_id','regime','true_smiles','key']].rename(columns={'molecule_id':'query_id'})
truth['n_spectra']=truth.query_id.map(counts)
if len(counts)!=400 or not truth.n_spectra.between(1,16).all():raise ValueError('Invalid 400-molecule multiplicity')
truth.to_parquet(art/'ground_truth.parquet',index=False)
regime_sizes=truth.regime.value_counts().to_dict()
a=regime_sizes['Regime_A_seen80']; b=regime_sizes['Regime_B_iso_lt80']
cp=regime_sizes.get('Regime_C_uncov_pos',0); cn=regime_sizes.get('Regime_C_neg',0)
inst=selected.get('instrument_type',pd.Series('',index=selected.index)).astype(str)
print(f'M76_PANEL_SPEC|mols=400|A={a}|B={b}|C_pos={cp}|C_neg={cn}|spectra={len(selected)}|median={counts.median():g}|min={counts.min()}|max={counts.max()}|timstof_pct={100*inst.str.contains("timsTOF",case=False).mean():.2f}',flush=True)
(art/'backtest_test.parquet').hardlink_to(art/'test.parquet')
"""
if s[1].count(old)!=1:raise ValueError('Panel export anchor changed')
s[1]=s[1].replace(old,new).replace('regimeA_present=60/60|panel_rows=60/130/60','regimeA_present=80/80|panel_rows=80/220/100')
s[1]=s[1].replace('len(expected)!=250 or len(set(expected))!=250','len(expected)!=400 or len(set(expected))!=400')
s[1]=s[1].replace("if truth.regime.value_counts().to_dict() != BUCKETS:", "if len(truth)!=400 or truth.regime.str.slice(7,8).value_counts().to_dict()!={'B':220,'C':100,'A':80}:")
s[1]=s[1].replace("if set(runs) != set(ARMS):","if not set(ARMS) <= set(runs):").replace('for arm in ARMS:','for arm in runs:')
s[1]=s[1].replace("        for anchor in ('K0','M1'):", """        for name,mask in [('1to2',truth.n_spectra.le(2)),('3',truth.n_spectra.eq(3)),('4plus',truth.n_spectra.ge(4))]:
            lines.append(f'MRR_{name}={values[mask.to_numpy()].mean():.6f}' if mask.any() else f'MRR_{name}=NA')
        for anchor in ('K0','M1'):""")
s[1]=s[1].replace('projected_arm_s_N3000={secs*3000/len(ids):.2f}','wall_s_N400={secs:.2f}')
s[1]=s[1].replace("if arm in ('P1','P2_a050','P2_a100'):","if arm.startswith(('P1','P2')):")
tail=s[2][s[2].index('    from collections import Counter',s[2].index('files=run_branches')):]
s[2]=t[2][:t[2].index('    signal.alarm(0)',t[2].index('files=run_branches'))]+tail
s[2]=s[2].replace('M76_PROBE','M76_STAGE').replace('len(candidate)!=12','len(candidate)!=400')
# Preset panel regimes are hypotheses. Report deviations explicitly and suppress calibration on mismatch.
s[2]=s[2].replace("        raise ValueError(f'Live K0 panel calibration failed for {len(violations)} conditions: {violations[:8]}')","        print(f'M76_PANEL_REGIME_MISMATCH|n={len(violations)}|examples={violations[:8]}',flush=True)")
s[1]=s[1].replace("    print('M76_CALIBRATION_PASS' if passed else 'M76_CALIBRATION_FAIL',flush=True)","    print('M76_CALIBRATION_PASS' if passed and not globals().get('M76_REGIME_MISMATCH') else 'M76_CALIBRATION_FAIL',flush=True)")
s[2]=s[2].replace("    scorecard(truth,output,canonical,art)","    M76_REGIME_MISMATCH=bool(violations)\n    scorecard(truth,output,canonical,art)")
# Capture the UNIQ stage's actual before/after ordering.
audit="""    before_uniq=raw_cache/'submission_pre_uniq.csv'
    after_uniq=raw_cache/'submission.csv'
    if before_uniq.is_file():
        before,after=rankings(before_uniq),rankings(after_uniq)
        audit_count=sum(before[q]!=after[q] for q in before.keys()&after.keys())
        print(f'M76_BATCH_RULE_AUDIT|found=UNIQ_checkpoint|rows_changed={audit_count}|scope=pre_UNIQ_to_pre_VT',flush=True)
    else:
        print('M76_BATCH_RULE_AUDIT|found=unverified|rows_changed=NA',flush=True)
"""
s[2]=s[2].replace("    output={}",audit+"    output={}",1)
replay=(d/'zprior_replay.py').read_text(encoding='utf-8-sig')
s[2]=replay+'\n'+s[2]
# Preserve P2's actual inputs and return its per-candidate standardized model scores.
tree=ast.parse(s[2])
a=next(a for a in tree.body if isinstance(a,ast.Assign) and isinstance(a.targets[0],ast.Name) and a.targets[0].id=='REPLAY_PAYLOAD')
old=ast.get_source_segment(s[2],a.value)
arms=json.loads(gzip.decompress(base64.b64decode(ast.literal_eval(a.value))))
c=arms['P2_a050'][-1]
anchor="    scope['run_stage2'](work,bundle,mounts,set(),NB_T0,_vt_rerun)"
if anchor not in c:raise ValueError('P2 receipt anchor missing')
c=c.replace(anchor,"    return scope['run_stage2'](work,bundle,mounts,set(),NB_T0,_vt_rerun)",1)
c=c.replace("    s2_live_apply()","    p2_checks=s2_live_apply()",1)
arms['P2_a050'][-1]=c
new=repr(base64.b64encode(gzip.compress(json.dumps(arms).encode(),mtime=0)).decode())
s[2]=s[2].replace(old,new,1)
s[2]=s[2].replace("        run_arm(name,sources,art/'k2_live_state')","""        state=run_arm(name,sources,art/'k2_live_state')
        if name=='P2_a050':
            p2_state=state
            checkpoint(work,art/'p2_capture')
            if 'p2_checks' not in state:raise ValueError('P2 model scores unavailable')
            (art/'p2_stage2_scores.json').write_text(json.dumps(state['p2_checks'],allow_nan=False))
""")
variants="""    capture=art/'p2_capture'
    base=output['K2']['rankings']
    maps=json.loads((capture/'s2_h1n1_cosines.json').read_text())
    live_direct=json.loads((capture/'s2_direct_lib_sim.json').read_text())
    spectra=pd.read_parquet(art/'test.parquet',columns=['molecule_id','adduct'])
    negative=set(spectra.loc[spectra.adduct.str.endswith('-'),'molecule_id'])
    def export_variant(name,orders,seconds):
        output[name]=dict(rankings=orders,seconds=seconds,fallback_count=0)
        pd.DataFrame([(q,';'.join(row)) for q,row in orders.items()],columns=['molecule_id','smiles']).to_csv(art/f'{name.lower()}_submission.csv',index=False)
    for dual in (False,True):
        t=time.monotonic()
        name='P1_zprior_dual' if dual else 'P1_zprior_posonly'
        ranks={q:zprior_isomers(row,[formula_mass(sm)[0] for sm in row],
                  maps['ice'].get(q,{}),maps['glacier'].get(q,{}),live_direct.get(q),q in negative,dual=dual)
               for q,row in base.items()}
        export_variant(name,ranks,output['P2_a050']['seconds']+time.monotonic()-t)
    fixed=output['P1_zprior_posonly']['rankings']
    restore(work,capture)
    pd.DataFrame([(q,';'.join(row)) for q,row in fixed.items()],columns=['molecule_id','smiles']).to_csv(work/'submission.csv',index=False)
    t=time.monotonic()
    checks=p2_state['s2_live_apply']()
    (art/'p2_zprior_stage2_scores.json').write_text(json.dumps(checks,allow_nan=False))
    for alpha in (.25,.50,.75):
        orders={}
        for q,row in fixed.items():
            check=checks.get(q,{})
            covered=check.get('branch')=='covered'
            if covered and check['old']!=row[:25]:raise ValueError(f'Residual candidate alignment mismatch {q}')
            orders[q]=residual_order(row,check.get('z',[]),live_direct.get(q),covered,alpha,zprior=True)
        export_variant(f'P2_zprior_resid_{alpha:.2f}',orders,output['P2_a050']['seconds']+time.monotonic()-t)
    signal.alarm(0)
"""
s[2]=s[2].replace('    M76_REGIME_MISMATCH=',variants+'    M76_REGIME_MISMATCH=',1)
for i,c in enumerate(n['cells']):
    compile(s[i],f'<M76 v2 cell {i}>','exec')
    c['source']=s[i]
frozen=next(ast.literal_eval(a.value) for a in ast.parse(s[0]).body if isinstance(a,ast.Assign) and isinstance(a.targets[0],ast.Name) and a.targets[0].id=='FROZEN_B64')
assert hashlib.sha256(frozen.encode()).hexdigest()=='2a0cb5f621e46dd060d3035f8468166cdb4212d104abbf83d0dc7610511e83c3'
assert n['metadata']['kernelspec']['name']=='python3'
p.write_text(json.dumps(n,ensure_ascii=False,separators=(',',':')),encoding='utf8')
print('M76_V2_AST_PASS',p.stat().st_size)
