import csv
import gc
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import fmean, pstdev

WORKER_SOURCE = __WORKER__

def before_hour(start, hour, now):
    return now-start < hour*3600

def tail_rank(base, scores, eligible):
    if not eligible or len(base)<3 or len(scores)!=len(base)-1:
        return base,False
    valid=[s for s in scores if s is not None and math.isfinite(s)]
    if len(valid)<2 or (sd:=pstdev(valid))<1e-6:
        return base,False
    mean=fmean(valid)
    z=[max(-3.,min(3.,(s-mean)/sd)) if s is not None and math.isfinite(s) else 0. for s in scores]
    order=sorted(range(len(z)),key=lambda i:-math.log(i+2)+.30*z[i],reverse=True)
    return [base[0]]+[base[i+1] for i in order],True

def s1_fixture():
    b=['head','a','b','c']
    assert tail_rank(b,[0.,1.,3.],True)==(['head','c','a','b'],True)
    assert tail_rank(b,[0.,1.,3.],False)==(b,False)
    assert tail_rank(b,[2.,2.,2.],True)==(b,False)
    assert before_hour(100,8.35,101) and not before_hour(0,8.35,30100)

def fiora_hook(start, comp, library_max):
    t0=time.time()
    work=Path('/kaggle/working')
    path=work/'submission.csv'
    def read(p):
        with p.open(newline='',encoding='utf-8-sig') as f:
            reader=csv.DictReader(f)
            fields=reader.fieldnames
            return fields,list(reader)
    fields,rows=read(path)
    sample_fields,sample=read(Path(comp)/'sample_submission.csv')
    ids=[r['molecule_id'] for r in rows]
    assert fields==sample_fields==['molecule_id','smiles'] and ids==[r['molecule_id'] for r in sample] and len(set(ids))==len(ids)
    def split(s):
        parts=s.split(';')
        assert 1<=len(parts)<=25 and all(p.strip() and p.strip().lower()!='nan' for p in parts)
        return parts
    for r in rows:split(r['smiles'])
    eligible={}
    scores={}
    scored=changed=0
    vram=0
    guard=not before_hour(start,8.35,time.time())
    if not guard:
        import torch
        import pandas as pd
        from rdkit import rdBase
        assert rdBase.rdkitVersion=='2026.03.3',rdBase.rdkitVersion
        gc.collect()
        torch.cuda.empty_cache()
        before=path.read_bytes()
        ev=pd.read_parquet(work/'frozen_candidate_evidence.parquet',columns=['molecule_id','library_max','processed'])
        live=ev.loc[ev.processed].assign(molecule_id=lambda f:f.molecule_id.astype(str)).groupby('molecule_id').library_max.max().to_dict()
        sim_path=work/'direct_lib_sim.json'
        sim=json.loads(sim_path.read_text()) if sim_path.is_file() else live
        lm=library_max(str(work),globals())
        asset_root=Path('/kaggle/input')
        runtime,=[p.parent for p in asset_root.rglob('manifest.json') if 'casmi26-fiora-runtime-mount' in p.parts and p.parent.name=='fiora_runtime']
        ckpt,=[p for p in asset_root.rglob('fiora_timstof_best.pt') if 'casmi26-fiora-timstof-ft' in p.parts]
        test=Path(comp)/'test.parquet'
        raw=pd.read_parquet(test,columns=['molecule_id','adduct','ms2_mzs','ms2_normalized_intensities','collision_energy_ev'])
        probes,pos=neg_queries(test)
        for r in rows:
            q=r['molecule_id']
            lim,lib=sim.get(q),lm.get(q)
            if q in live and q not in pos and q in probes and lim is not None and lib is not None and math.isfinite(lim) and math.isfinite(lib) and lim<.80 and lib<.825:
                eligible[q]=split(r['smiles'])[1:25]
        if probes:
            dry=next(iter(probes.values()))
        else:
            dry=None
            for r in raw.itertuples(index=False):
                peaks=[(float(m),float(y)) for m,y in zip(r.ms2_mzs,r.ms2_normalized_intensities) if math.isfinite(m) and math.isfinite(y) and m>0 and y>0]
                if len(peaks)>=3:
                    mz,it=zip(*peaks)
                    dry=dict(mz=mz,it=it,ce=[20.,40.])
                    break
            assert dry is not None,'No usable preview spectrum'
        req={'__s1_dryrun__':dict(smiles=['O=C(O)c1ccccc1','CC(=O)Oc1ccccc1C(=O)O'],spec=dry)}
        req.update({q:dict(smiles=tail,spec=probes[q]) for q,tail in eligible.items() if len(tail)>=2})
        deadline=start+8.58*3600
        if time.time()+6>=deadline:
            guard=True
        else:
            with tempfile.TemporaryDirectory(dir=work) as tmp:
                folder=Path(tmp)
                worker=folder/'worker.py'
                worker.write_text(WORKER_SOURCE,encoding='utf-8')
                inp,out=folder/'request.json',folder/'result.json'
                inp.write_text(json.dumps(req,allow_nan=False))
                env=dict(os.environ,FIORA_RUNTIME_DIR=str(runtime),FIORA_RUNTIME_MANIFEST_SHA='9fe12a1b8bcd3aad20916a607e7d6bd652dc3b49fa9a5210cb472d75ede45566',FIORA_FT_CHECKPOINT=str(ckpt),CUDA_VISIBLE_DEVICES='0')
                try:
                    job=subprocess.run([sys.executable,str(worker),str(inp),str(out),str(deadline-5)],env=env,timeout=max(1,deadline-time.time()),capture_output=True,text=True)
                except subprocess.TimeoutExpired:
                    guard=True
                else:
                    if job.stdout: print(job.stdout,end='',flush=True)
                    if job.returncode:raise RuntimeError(job.stderr[-6000:])
                    scores=json.loads(out.read_text())['scores']
                    probe=scores.pop('__s1_dryrun__',None)
                    assert probe is not None and len(probe)==2 and all(v is not None and math.isfinite(v) for v in probe)
                    guard=len(scores)<len(req)-1
            assert path.read_bytes()==before
        vram=round(max(torch.cuda.max_memory_reserved(i) for i in range(torch.cuda.device_count()))/2**20)
        gc.collect()
        torch.cuda.empty_cache()
    result=[]
    for r in rows:
        q=r['molecule_id']
        old=r['smiles']
        base=split(old)
        new,ok=tail_rank(base,scores.get(q,[]),q in eligible)
        assert len(new)==len(base) and new[0]==base[0]
        value=';'.join(new) if new!=base else old
        assert q in eligible or value==old
        scored+=ok
        changed+=value!=old
        result.append({**r,'smiles':value})
    if changed:
        tmp=path.with_suffix('.s1-fiora.tmp')
        with tmp.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(result)
        assert read(tmp)==(fields,result)
        os.replace(tmp,path)
    print(f'SUB_S1_FIORA_RECEIPT|total_mols={len(ids)}|eligible_neg_lt80={len(eligible)}|fiora_scored={scored}|fiora_changed={changed}|rank1_exact=True|ge80_byte_exact=True|time_guard_hit={guard}|dt_fiora_s={time.time()-t0:.3f}|elapsed_s={time.time()-start:.3f}|peak_vram_mib={vram}',flush=True)

s1_fixture()
fiora_hook(globals()['_S1_START_T0'],globals()['COMP'],globals()['_c2_libmax'])

