import ast,builtins,json,symtable
from pathlib import Path
root=Path('casmi26_gold')
dst=root/'neon_np234_m76_cache_gpu'
original=Path('work/exec139-neon-source.py').read_text(encoding='utf8')
src=original[original.index('import importlib.util'):original.index('    w_sum = sum(used_weights.values())')]
assert src.count('if len(cands) < 3 or mid not in test_mids:')==1
src=src.replace('if len(cands) < 3 or mid not in test_mids:','if not cands or mid not in test_mids:')
assert src.count('if lib_max_map.get(mid, 0.0) >= lib_shield_tau:')==1
src=src.replace('if lib_max_map.get(mid, 0.0) >= lib_shield_tau:','if lib_max_map.get(mid, 0.0) >= lib_shield_tau:')
src+='''    if not audit["all_eight_self_ok"]:
        raise RuntimeError(f"incomplete 8-model scores: {audit}")
    return model_scores
'''
common=r'''
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('/kaggle/input')
WORK=Path('/kaggle/working')
ASSETS='casmi26-attributed-v4g-reproduction-assets'
NEON='casmi26-neon-3neural-scorers'
CHECKPOINTS=('em_fpformer_v1.pt','specconv_fp_v1.pt','cross_attn_v3.pt',
             'isoset_crossattn_v2.pt','molgraph_2d_v2.pt','atompeak_bridge_v1.pt',
             'fragdiff_v2.pt','fragdiff_bridge_v1.pt')
CHANNELS=('em_fpformer','specconv','cross_attn','isoset_crossattn','molgraph_2d',
          'atompeak_bridge','fragdiff_emformer','fragdiff_bridge')
def find(name,slug,suffix=None):
    hits=[p for p in ROOT.rglob(name) if slug in p.parts and (suffix is None or p.as_posix().endswith(suffix))]
    if len(hits)!=1:raise RuntimeError(f'{slug}/{name}: {hits}')
    return hits[0]
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
'''
worker=common+r'''
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from neon_capture_runtime import run_neon17_e160_12arch_fdb_fusion

def go():
    worker=int(sys.argv[1])
    batches=json.loads((WORK/f'neon_jobs_{worker}.json').read_text())
    bits=find('fp_bits.npy',ASSETS,'casmi26-v2-pool/fp_bits.npy')
    code=find('fpnet6.py',ASSETS,'casmi26-v4b-models/code/casmi/fpnet6.py')
    models=find(CHECKPOINTS[0],NEON).parent
    taut=rdMolStandardize.TautomerEnumerator()
    for ix in batches:
        pre=WORK/f'neon_batch_{ix}'
        sub=pd.read_csv(pre.with_suffix('.csv'),dtype=str,keep_default_na=False)
        torch.cuda.reset_peak_memory_stats()
        start=time.monotonic()
        result=run_neon17_e160_12arch_fdb_fusion(WORK,pre.with_suffix('.csv'),
            test_parquet=pre.with_suffix('.parquet'),device='cuda:0',alpha_jn=0.,
            lib_shield_override={},models_dir_override=models,fp_bits_override=bits,
            v2_pool_override=bits.parent,casmi_code_override=code.parent.parent)
        rows=[]
        assert set(result)==set(CHANNELS),set(result)
        for row in sub.itertuples(index=False):
            smiles=row.smiles.split(';')
            vectors=[np.asarray(result[c][row.molecule_id],dtype=float) for c in CHANNELS]
            assert all(v.shape==(len(smiles),) for v in vectors),(row.molecule_id,[v.shape for v in vectors])
            for rank,sm in enumerate(smiles,1):
                mol=Chem.MolFromSmiles(sm)
                ik=Chem.MolToInchiKey(taut.Canonicalize(mol))[:14] if mol is not None else None
                scores={c:float(v[rank-1]) for c,v in zip(CHANNELS,vectors)}
                finite=[v for v in scores.values() if np.isfinite(v)]
                rows.append(dict(panel=row.panel,mol_id=row.molecule_id,cand_rank=rank,smiles=sm,
                                 inchikey14=ik,**scores,neon_mean=float(np.mean(finite)) if finite else None))
        out=WORK/f'neon_result_{ix}'
        pd.DataFrame(rows).to_parquet(out.with_suffix('.tmp'),index=False)
        out.with_suffix('.tmp').replace(out.with_suffix('.parquet'))
        stats=dict(elapsed=time.monotonic()-start,peak=torch.cuda.max_memory_reserved()/2**20)
        out.with_suffix('.tmp').write_text(json.dumps(stats))
        out.with_suffix('.tmp').replace(out.with_suffix('.json'))
        print(f'NEON_BATCH|worker={worker}|batch={ix}|mols={len(sub)}|{stats}',flush=True)

if __name__=='__main__':go()
'''
main=common+r'''
START=time.monotonic()
wheel=find('rdkit-2026.3.3-cp313-cp313-manylinux_2_28_x86_64.whl','rdkit-2026-3-3-wheel','/metric/rdkit-2026-3-3-wheel/rdkit-2026.3.3-cp313-cp313-manylinux_2_28_x86_64.whl')
subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps',str(wheel)],check=True)
import numpy as np
import pandas as pd
import torch
from rdkit import rdBase

assert rdBase.rdkitVersion=='2026.03.3'
assert torch.cuda.device_count()==2,torch.cuda.device_count()
bits=find('fp_bits.npy',ASSETS,'casmi26-v2-pool/fp_bits.npy')
adapter=find('fpnet6.py',ASSETS,'casmi26-v4b-models/code/casmi/fpnet6.py')
assert sha(bits)=='c3869e86449d6fed6e79e9655f8a7d35bd55c3138ecddfc1dae5072627e78677'
assert sha(adapter)=='32542bb0039b2d24d9911030559f13221e630cef7df0d10c7d65f54424da2633'
for path in (bits,adapter):print(f'NEON_DEP|path={path}|sha256={sha(path)}',flush=True)
model_paths=[find(name,NEON) for name in CHECKPOINTS]
assert len({p.parent for p in model_paths})==1
for p in model_paths: print(f'NEON_PIN|path={p}|sha256_prefix={sha(p)[:16]}',flush=True)
panels={}
specs={}
for panel,cache_slug,raw_slug,file,n,r,digest in [
 ('NP234','casmi26-np234-timstof-cache-gpu','casmi26-np234-timstof-cache-gpu','np234_timstof_raw_scores.parquet',234,114943,'a1e246787f558fa4c34dfd3d358cd880c1225b588629393eb219c52792605052'),
 ('M76','casmi26-m76-live-k0-150-v3','casmi26-m76-q2-clean-ablation-gpu','m76_q2_raw_scores.parquet',150,65039,'50cc5569e9b304d4863f1286d424b8c4e0d234bc99967bd95e736392b77fd959')]:
    cache=find('ground_truth.parquet',cache_slug).parent
    raw_path=find(file,raw_slug)
    assert sha(raw_path)==digest,(panel,sha(raw_path),digest)
    raw=pd.read_parquet(raw_path)
    spec=pd.read_parquet(cache/'test.parquet')
    spec['molecule_id']=spec.molecule_id.astype(str)
    base=pd.read_csv(cache/'m1_submission.csv',dtype=str,keep_default_na=False)
    base['smiles']=base.smiles.map(lambda x:';'.join(x.split(';')[:25]))
    assert len(raw)==r and len(base)==n and base.molecule_id.nunique()==n
    all_rows=raw.loc[(~raw.blind)&raw['view'].eq('all')&raw.channel.eq('v10')]
    expected={q:set(g.smiles) for q,g in all_rows.groupby('query_id')}
    assert expected=={q:set(s.split(';')) for q,s in zip(base.molecule_id,base.smiles)}
    spectra_rows=raw.loc[raw['view'].eq('spectrum')]
    ids=spectra_rows.spectrum_id.astype(int).to_numpy()
    assert 0<=ids.min() and ids.max()<len(spec)
    assert (spec.molecule_id.to_numpy()[ids]==spectra_rows.query_id.to_numpy()).all()
    assert (spec.adduct.to_numpy()[ids]==spectra_rows.adduct.to_numpy()).all()
    assert set(spec.molecule_id)==set(base.molecule_id)
    print(f'NEON_PANEL|{panel}|mols={n}|spectra={len(spec)}|raw={r}|sha256={digest}',flush=True)
    panels[panel]=base.assign(panel=panel)
    specs[panel]=spec

all_ids=pd.concat(panels.values(),ignore_index=True)
shards=[all_ids.iloc[g::2].reset_index(drop=True) for g in range(2)]
jobs=[[],[]]
for g,shard in enumerate(shards):
    for j,group in enumerate([shard.iloc[:5]]+[shard.iloc[i:i+48] for i in range(5,len(shard),48)]):
        idx=g+2*j
        jobs[g].append(idx)
        base=WORK/f'neon_batch_{idx}'
        group.to_csv(base.with_suffix('.csv'),index=False)
        subset=[specs[p].loc[specs[p].molecule_id.isin(part.molecule_id)] for p,part in group.groupby('panel')]
        assert group.molecule_id.nunique()==len(group)
        pd.concat(subset,ignore_index=True).to_parquet(base.with_suffix('.parquet'),index=False)
    (WORK/f'neon_jobs_{g}.json').write_text(json.dumps(jobs[g]))
(WORK/'neon_capture_runtime.py').write_text(RUNTIME,encoding='utf8')
(WORK/'neon_capture_worker.py').write_text(WORKER,encoding='utf8')
out=WORK/'neon_np234_m76_scores.parquet'
def export():
    paths=sorted(WORK.glob('neon_result_*.parquet'))
    if not paths:return None
    result=pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True)
    assert not result.duplicated(['panel','mol_id','cand_rank']).any()
    tmp=out.with_suffix('.tmp')
    result.to_parquet(tmp,index=False)
    tmp.replace(out)
    return result
processes=[]
warm=None
try:
    began=time.monotonic()
    for g in range(2):
        env={**os.environ,'CUDA_VISIBLE_DEVICES':str(g),'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'1'}
        processes.append(subprocess.Popen([sys.executable,'-u',str(WORK/'neon_capture_worker.py'),str(g)],env=env))
    seen=0
    while True:
        complete=list(WORK.glob('neon_result_*.json'))
        if len(complete)!=seen:export();seen=len(complete)
        if warm is None and all((WORK/f'neon_result_{g}.json').is_file() for g in range(2)):
            warm=time.monotonic()-began
            peak=max(json.loads((WORK/f'neon_result_{g}.json').read_text())['peak'] for g in range(2))
            print(f'NEON_WARMUP|mols=10|elapsed_s={warm:.2f}|sec_per_mol={warm/10:.3f}|est_400mol_min={warm*40/60:.2f}|peak_vram_mib={peak:.1f}',flush=True)
        codes=[p.poll() for p in processes]
        if any(c not in (None,0) for c in codes):raise RuntimeError(f'NEON workers failed: {codes}')
        if all(c==0 for c in codes):break
        if time.monotonic()-START>=90*60-30:
            print('NEON_CACHE_PARTIAL|reason=wall_guard',flush=True)
            break
        time.sleep(.5)
finally:
    for proc in processes:
        if proc.poll() is None:proc.kill()
    for proc in processes:proc.wait()
    result=export()
assert result is not None
counts=result.groupby('panel').mol_id.nunique().to_dict()
if counts=={'M76':150,'NP234':234}:
    peak=max(json.loads(p.read_text())['peak'] for p in WORK.glob('neon_result_*.json'))
    finite=np.isfinite(result[list(CHANNELS)].to_numpy()).mean()*100
    total=time.monotonic()-START
    print(f'NEON_CACHE_DONE|rows={len(result)}|np234_mols=234|m76_mols=150|finite_pct={finite:.2f}|wall_s={total:.2f}|peak_vram_mib={peak:.1f}|est_400mol_min={total*400/384/60:.2f}',flush=True)
else:
    print(f'NEON_CACHE_PARTIAL|rows={len(result)}|mols={counts}',flush=True)
'''
code='RUNTIME='+repr(src)+'\nWORKER='+repr(worker)+'\n'+main
for name,source in [('runtime',src),('worker',worker),('notebook',code)]:
    compile(source,name,'exec')
    t=symtable.symtable(source,name,'exec')
    known=set(dir(builtins))|{'__file__','__name__'}|{x.get_name() for x in t.get_symbols() if x.is_assigned() or x.is_imported() or x.is_namespace()}
    def missing(scope):
        return {x.get_name() for x in scope.get_symbols() if x.is_referenced() and x.is_global() and x.get_name() not in known}.union(*(missing(c) for c in scope.get_children()))
    assert not missing(t),(name,missing(t))
q6=json.loads((root/'sub_q6_q4_swap70'/'kernel-metadata.json').read_text())
v10=json.loads(Path('work/exec138-v10-remote/kernel-metadata.json').read_text())
assets='dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets'
assert assets in q6['dataset_sources']
slug='casmi26-neon-np234-m76-cache-gpu'
meta={**v10,'id':'krishnaanchal/'+slug,'title':slug,'code_file':'notebook.ipynb','enable_gpu':True,'machine_shape':'NvidiaTeslaT4',
      'dataset_sources':['metric/rdkit-2026-3-3-wheel','cosmorin/casmi26-neon-3neural-scorers',assets]}
for k in ('id_no','docker_image'):meta.pop(k,None)
assert [len(meta[k]) for k in ('competition_sources','dataset_sources','kernel_sources')]==[1,3,3]
assert meta['enable_internet'] is False and all(s.count('/')==1 for s in meta['kernel_sources'])
assert main.index("'pip','install'")<main.index('from rdkit')
dst.mkdir(exist_ok=True)
(dst/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3')),
        cells=[dict(cell_type='code',id='neon-cache',metadata={},execution_count=None,outputs=[],source=code.splitlines(keepends=True))])
(dst/'notebook.ipynb').write_text(json.dumps(nb,indent=1),encoding='utf8')
print('NEON_DEPS_RESOLVED|fp_bits='+assets+'|fpnet6='+assets+'|extra_datasets=0')
print('NEON_CACHE_AST_PASS|undefined=0|rdkit_first=True|models=8|mounts=1/3/3|m76_unversioned=True')


