import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def neg_queries(test):
    test=Path(test)
    cols=['molecule_id','adduct','ms2_mzs','ms2_normalized_intensities']
    if 'collision_energy_ev' in pq.ParquetFile(test).schema_arrow.names:
        cols.append('collision_energy_ev')
    f=pd.read_parquet(test,columns=cols)
    pos=set(f.loc[f.adduct.astype(str).str.endswith('+'),'molecule_id'].astype(str))
    out={}
    for r in f[f.adduct.eq('[M-H]-')].itertuples(index=False):
        mid=str(r.molecule_id)
        if mid in pos or mid in out:
            continue
        mz,it=np.asarray(r.ms2_mzs,float),np.asarray(r.ms2_normalized_intensities,float)
        if mz.shape!=it.shape:
            continue
        p=np.isfinite(mz)&np.isfinite(it)&(mz>0)&(it>0)
        if p.sum()<3:
            continue
        e=getattr(r,'collision_energy_ev',None)
        e=np.asarray(e if e is not None else [],float).reshape(-1)
        e=e[np.isfinite(e)&(e>1)&(e<=100)]
        out[mid]=dict(mz=mz[p].tolist(),it=it[p].tolist(),ce=[float(e.mean())] if len(e) else [20.,40.])
    return out,pos


def run_scores(entries,test,phase,budget=600.):
    probes,pos=neg_queries(test)
    req={str(k):dict(smiles=list(v),spec=probes[str(k)]) for k,v in entries.items()
         if str(k) in probes and len(v)>=2}
    root=Path('/kaggle/input')
    pin='f055f4876db8b595196a60b0608a4d0829c09249b360003e034200b53dd91ad8'
    path=next(p for p in root.rglob('fiora_timstof_best.pt') if 'casmi26-fiora-timstof-ft' in p.parts)
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==pin
    start=time.monotonic()
    result={'scores':{},'skipped':0}
    if req:
        worker=Path('/kaggle/working/_fiora_neg_worker.py')
        with tempfile.TemporaryDirectory(dir='/kaggle/working') as t:
            p=Path(t); inp=p/'req.json'; out=p/'res.json'
            inp.write_text(json.dumps(req,allow_nan=False))
            job=subprocess.run([sys.executable,str(worker),str(inp),str(out),str(time.time()+budget-6.)],
                               capture_output=True,text=True,timeout=budget,
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'))
            if job.returncode:
                raise RuntimeError((job.stderr.splitlines() or ['FIORA worker failed'])[-1])
            result=json.loads(out.read_text())
    scores=result['scores']
    assert not (scores.keys()&pos)
    print(f'[fiora-neg] {phase} SHA256 verified eligible={len(req)} scored={len(scores)} '
          f'fallback_candidates={result["skipped"]} positive_scored=0 secs={time.monotonic()-start:.2f}',flush=True)
    return scores


def rerank_tail(path,test,is_rerun):
    path=Path(path)
    start=time.monotonic()
    data=pd.read_csv(path,dtype=str,keep_default_na=False)
    original=dict(zip(data.molecule_id,data.smiles))
    try:
        _,pos=neg_queries(test)
        candidates={m:s.split(';')[1:25] for m,s in original.items() if len(s.split(';'))>=3}
        values=run_scores(candidates,test,'tail',budget=max(1.,595.-(time.monotonic()-start)))
        updated=dict(original)
        for mid,scores in values.items():
            s=original[mid].split(';')
            z=np.asarray(scores,np.float64)
            ok=np.flatnonzero(np.isfinite(z))
            if len(ok)<2:
                continue
            finite=z[ok]
            total=-1.5*np.log(ok+2)+.40*(finite-finite.mean())/max(finite.std(),1e-8)
            order=ok[np.argsort(-total,kind='stable')]
            for i,j in zip(ok,order):
                s[i+1]=original[mid].split(';')[j+1]
            updated[mid]=';'.join(s)
        assert all(updated[m]==original[m] for m in original.keys()&pos)
        assert all(updated[m].split(';',1)[0]==s.split(';',1)[0] for m,s in original.items())
        assert time.monotonic()-start<600.
        data['smiles']=data.molecule_id.map(updated)
        tmp=path.with_name(path.name+'.fiora_tmp')
        data.to_csv(tmp,index=False)
        os.replace(tmp,path)
        print(f'[fiora-neg] tail changed={sum(updated[m]!=s for m,s in original.items())} '
              f'positive_changed=0 rank1_changed=0 secs={time.monotonic()-start:.2f}',flush=True)
    except Exception as exc:
        if not is_rerun:
            raise
        print(f'[fiora-neg] tail fallback {type(exc).__name__}: {str(exc)[:140]}',flush=True)
