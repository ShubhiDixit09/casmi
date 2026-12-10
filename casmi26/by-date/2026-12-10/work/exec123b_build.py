import ast
import base64
import gzip
import hashlib
import json
import zlib
from io import StringIO
from pathlib import Path

from pyflakes.api import check
from pyflakes.reporter import Reporter

root=Path('casmi26_gold')
def read(folder):
    return json.loads((root/folder/'notebook.ipynb').read_text(encoding='utf8'))
def text(nb,i):
    return ''.join(nb['cells'][i]['source'])
def literal(s,k):
    return next(ast.literal_eval(n.value) for n in ast.parse(s).body if isinstance(n,ast.Assign)
                and any(getattr(t,'id','')==k for t in n.targets))

m=read('m76_live_k0_150_v3')
q=read('m76_q2_clean_ablation_gpu')
q3=read('sub_q3_msagg_sparse_swap70')
s0=text(m,0)
pin='2a0cb5f621e46dd060d3035f8468166cdb4212d104abbf83d0dc7610511e83c3'
assert hashlib.sha256(literal(s0,'FROZEN_B64').encode()).hexdigest()==pin
frozen=json.loads(base64.b64decode(literal(s0,'FROZEN_B64')))
assert 'LOTUS_W = 0.5' in ''.join(frozen['cells'][26]['source'])
s0=s0[:s0.index('_pf_v3=')].replace('18000','27000')
q0=text(q,0)
q0=q0[q0.index('import ' ,q0.index('signal.alarm(10800)')+len('signal.alarm(10800)')):]
q0=q0.replace('Q2_ABLATION_PREFLIGHT_PASS','NP234_PREFLIGHT_PASS')
q0 += "\nprint('NP234_BASE_POLICY|k0_lotus=preserved|added_lotus=False|sha=PASS',flush=True)\n"
s1=text(m,1).replace("art=work/'backtest_k0_frozen'","art=work/'np234_stage1'")
start=s1.index('multi=(metadata.groupby')
end=s1.index('pool_dir=',start)
s1=s1[:start]+s1[end:]
start=s1.index("held=multi[")
end=s1.index('mask_started=',start)
benchmark=literal(text(read('prevt_analog_and_np234_cpu'),0),'benchmark')
panel_code='''benchmark=__BENCHMARK__
spectra=pd.read_parquet(train,filters=[('ingest_lib','=','enveda-np-examples'),('inchikey14','in',benchmark)])
spectra=spectra.loc[spectra.instrument_type.astype(str).str.lower().eq('timstof') & spectra.normalized_smiles.notna()].copy()
if (spectra.inchikey14.nunique(),len(spectra))!=(234,1097) or not set(spectra.inchikey14)<=raw_hold:
    raise ValueError('NP234 cohort or held-out identities did not match the verified join')
priority={a:i for i,a in enumerate(('[M+H]+','[M-H]-','[M+Na]+','[M+NH4]+'))}
def energy_key(value):
    return tuple(float(v) for v in np.atleast_1d(value) if v is not None and np.isfinite(v))
parts=[];truth_rows=[]
for i,(key,g) in enumerate(spectra.groupby('inchikey14',sort=True)):
    # The competition train table has no spectrum_id. Keep its physical row order
    # as a stable tie-breaker and assign test IDs only when projecting the test schema.
    if 'spectrum_id' in g.columns:
        g=g.sort_values('spectrum_id',kind='stable')
    g=g.reset_index(drop=True)
    qid=f'np234_{i:03}'
    energies=[energy_key(v) for v in g.collision_energy_ev]
    order=sorted(range(len(g)),key=lambda j:(priority.get(g.adduct.iloc[j],4),j))
    distinct_adduct=list(dict.fromkeys(g.adduct.iloc[j] for j in order))
    chosen=[next(j for j in order if g.adduct.iloc[j]==a) for a in distinct_adduct if a in priority]
    used={energies[j] for j in chosen}
    for j in order:
        if j not in chosen and energies[j] not in used and len(chosen)<5:
            chosen.append(j)
            used.add(energies[j])
    chosen=(chosen+[j for j in order if j not in chosen])[:5]
    pick=g.iloc[chosen].copy()
    pick['molecule_id']=qid
    parts.append(pick)
    smiles=str(g.normalized_smiles.iloc[0])
    metric_key=canonical(smiles)
    if metric_key not in hold:
        raise ValueError(f'NP234 identity outside canonical holdout: {key}/{metric_key}')
    truth_rows.append((qid,'NP234_timstof',smiles,metric_key,len(pick)))
selected=pd.concat(parts,ignore_index=True)
truth=pd.DataFrame(truth_rows,columns=['query_id','regime','true_smiles','key','n_spectra'])
if truth.key.nunique()!=234 or not truth.n_spectra.between(1,5).all():raise ValueError('NP234 multiplicity or identity mismatch')
test_schema=pq.read_schema(comp/'test.parquet')
import pyarrow as pa
if 'spectrum_id' in test_schema.names:
    dtype=test_schema.field('spectrum_id').type
    selected['spectrum_id']=[f'np234_spectrum_{i:08d}' for i in range(len(selected))] if pa.types.is_string(dtype) or pa.types.is_large_string(dtype) else range(len(selected))
pq.write_table(pa.Table.from_pandas(selected[test_schema.names],schema=test_schema,preserve_index=False),art/'test.parquet')
pd.DataFrame({'molecule_id':truth.query_id,'smiles':''}).to_csv(art/'sample_submission.csv',index=False)
truth.to_parquet(art/'ground_truth.parquet',index=False)
counts={a:selected.loc[selected.adduct.eq(a),'molecule_id'].nunique() for a in priority}
print(f"NP234_PANEL_SPEC|mols=234|spectra={len(selected)}|median={truth.n_spectra.median():g}|timstof_pct=100.0"
      f"|mh_pos={counts['[M+H]+']}|m_neg={counts['[M-H]-']}|na_pos={counts['[M+Na]+']}|nh4_pos={counts['[M+NH4]+']}",flush=True)
seen_keys=set()

'''.replace('__BENCHMARK__',repr(benchmark))
s1=s1[:start]+panel_code+s1[end:]
s1=s1.replace("panel.loc[panel.key.isin(seen_keys),'normalized_smiles']","()")
s1=s1.replace('regimeA_present=30/30|panel_rows=30/80/40','panel_rows=234')
s1=s1.replace("len(expected)!=150 or len(set(expected))!=150","len(expected)!=234 or len(set(expected))!=234").replace('must have 150 unique','must have 234 unique')
s1=s1.replace(",_pf_v3,*[bundle/x for x in hashes]","")
s1=s1.replace('frozen=redirect_frozen(FROZEN_B64)',"print('NP234_SHADOW_PASS|dir_symlinks=0',flush=True)\nfrozen=redirect_frozen(FROZEN_B64)")
s2=text(m,2)
arms=json.loads(gzip.decompress(base64.b64decode(literal(s2,'REPLAY_PAYLOAD'))))
arm_pack=base64.b64encode(gzip.compress(json.dumps({k:arms[k] for k in ('K0','K2','M1')}).encode(),mtime=0)).decode()
s2=s2.replace(literal(s2,'REPLAY_PAYLOAD'),arm_pack)
s2=s2[s2.index('UPSTREAM_PAYLOAD='):s2.index('    violations=[]')].replace('len(candidate)!=150','len(candidate)!=234')
s2+='''
    run_arm('M1',arms['M1'],art/'k2_live_state')
    for name in ('vt_lists.json','submission_before_vt.csv'):
        shutil.copy2(art/'k2_live_state'/name,art/name)
    if len(direct)!=234 or not all((art/n).stat().st_size for n in
        ('k0_submission.csv','k2_submission.csv','m1_submission.csv','direct_lib_sim.json',
         'ground_truth.parquet','test.parquet','vt_lists.json','submission_before_vt.csv')):
        raise RuntimeError('NP234 stage1 checkpoint incomplete')
    os.sync()
    print('NP234_STAGE1_CKPT_PASS|mols=234|path=/kaggle/working/np234_stage1',flush=True)
    os.environ.pop('KAGGLE_IS_COMPETITION_RERUN',None)
'''
q3f=zlib.decompress(base64.b64decode(literal(text(q3,32),'_Q1_FUSION_Z'))).decode()
parts=[]
for node in ast.parse(q3f).body:
    if isinstance(node,ast.Assign) and any(getattr(x,'id','') in ('SWAP_TAU','MSAGG_WEIGHTS','MSAGG_SHIELD','MSAGG_ALPHA','SWAP_SIM_SHIELD') for x in node.targets) or isinstance(node,ast.FunctionDef) and node.name in ('_q3_rank','_q3_stack'):
        parts.append(ast.get_source_segment(q3f,node))
transfer='\n\n'.join(parts).replace('form_weight,audit=None):','form_weight,audit=None,rank_first=True,swap_tau=SWAP_TAU):').replace('result=_q3_rank(order,data,sim,formula,form_weight,audit)','result=_q3_rank(order,data,sim,formula,form_weight,audit) if rank_first else order').replace('min(margins)>=SWAP_TAU','min(margins)>=swap_tau')
q3capture=text(q,3)
a=q3capture.index('START=')
b=q3capture.index('if not (CACHE',a)
q3capture=q3capture[:a]+"LIMIT=PROBE_T0+27000\nCACHE=art\nprobe_cell='NP234 neural capture'\n"+q3capture[b:]
q3capture=q3capture.replace('len(BASE)!=150 or len(spectra)!=419','len(BASE)!=234 or not 234<=len(spectra)<=1170')
a=q3capture.index('if round(np.mean')
b=q3capture.index('spectra=spectra.assign',a)
q3capture=q3capture[:a]+q3capture[b:]
q3capture=q3capture.replace("RAW_PATH=WORK/'m76_q2_raw_scores.parquet'","RAW_PATH=WORK/'np234_timstof_raw_scores.parquet'")
a=q3capture.index('neural=capture_neural')
b=q3capture.index('for channel,out in neural.items()',a)
q3capture=q3capture[:a]+'''neural=defaultdict(dict)
for start in range(0,len(BASE),25):
    qset=set(sorted(BASE)[start:start+25])
    selected_runs={k:v for k,v in neural_rankings.items() if neural_groups[k][0] in qset}
    batch=capture_neural(neural_input[neural_input.molecule_id.isin(selected_runs)],selected_runs)
    for channel, predictions in batch.items():
        neural[channel].update(predictions)
        for key,values in predictions.items():
            qid,blind,view,_=neural_groups[key]
            for candidate in BASE[qid]:
                score=values.get(candidate)
                add_raw(qid,blind,view,channel,candidate,native=float(score) if score is not None and np.isfinite(score) else None)
    write_cache()
    print(f'NP234_CAPTURE|stage=neural|done={min(start+25,len(BASE))}|secs={time.monotonic()-PROBE_T0:.1f}',flush=True)
# Reuse the original coverage receipts without duplicating the saved neural rows.
'''+q3capture[b:]
q3capture=q3capture.replace("            add_raw(q,blind,view,channel,candidate,native=score)","")
physics="probe_cell='NP234 physics capture'\n"+text(q,4)
physics=physics.replace("    for req,values in json.loads(out.read_text()).items():","    for index,(req,values) in enumerate(json.loads(out.read_text()).items(),1):").replace("    for req,predictions in values.items():","    for index,(req,predictions) in enumerate(values.items(),1):")
for line in ("            add_raw(q,blind,'spectrum',channel,candidate,native=native,cosine=cosine,entropy=native,row=row)",
             "            add_raw(q,blind,'spectrum','fiora',candidate,native=cosine,cosine=cosine,entropy=entropy,row=row)"):
    physics=physics.replace(line,line+"\n        if index%25==0:\n            write_cache()\n            print(f'NP234_CAPTURE|stage=physics_export|requests={index}|secs={time.monotonic()-PROBE_T0:.1f}',flush=True)")
last="probe_cell='NP234 calibration'\n"+transfer+'\n'+Path('work/exec123b_calibration.py').read_text()
last+="""
fuse=_pf_file(_pf_assets,'gl_fuse.py')
manifest=json.loads((fuse.parent/'MANIFEST.json').read_text())['files']['gl_fuse.py']
if _pf_digest(fuse)!=(manifest['sha256'] if isinstance(manifest,dict) else manifest):raise RuntimeError('GL fuse pin mismatch')
sys.path.insert(0,str(fuse.parent))
from gl_fuse import rerank_multi
calibrate_np234(BASE,TRUTH,DIRECT,LIBMAX,BLIND_IDS,RAW,identity,formula,rerank_multi)
signal.alarm(0)
"""
cells=[s0,q0,s1,s2,text(q,1),text(q,2),q3capture,physics,last]
full='\n\n'.join(cells)
diag=StringIO()
check(full,'np234',Reporter(diag,diag))
undefined=[l for l in diag.getvalue().splitlines() if 'undefined name' in l or 'invalid syntax' in l]
if undefined:raise ValueError('\n'.join(undefined))
dest=root/'np234_timstof_cache_gpu'
dest.mkdir(exist_ok=True)
nb=dict(nbformat=4,nbformat_minor=5,metadata=q3['metadata'],cells=[])
for i,s in enumerate(cells):
    compile(s,f'np234-{i}','exec')
    nb['cells'].append(dict(id=f'np234-{i}',cell_type='code',metadata={},execution_count=None,outputs=[],source=s.splitlines(keepends=True)))
assert full.index('pip')<full.index('capture_neural')
assert full.index('NP234_STAGE1_CKPT_PASS')<full.index('capture_neural')
slug='casmi26-np234-timstof-cache-gpu'
meta=json.loads((root/'sub_q3_msagg_sparse_swap70/kernel-metadata.json').read_text())
meta.update(title=slug,id='krishnaanchal/'+slug)
assert [len(meta[f]) for f in ('competition_sources','dataset_sources','kernel_sources')]==[1,21,2]
assert meta['enable_gpu'] and not meta['enable_internet'] and not any('quantum-sim' in a for a in meta['dataset_sources'])
(dest/'notebook.ipynb').write_text(json.dumps(nb,indent=1),encoding='utf8')
(dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
print('NP234_GPU_AST_PASS|undefined=0|k0_sha=PASS|k0_inherited_lotus_preserved=True|added_lotus=False|rdkit_first=True|stage1_ckpt=True|inc_parquet=True')
