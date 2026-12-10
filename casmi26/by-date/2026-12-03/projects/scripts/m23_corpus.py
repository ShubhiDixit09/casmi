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

ROOT,WORK=Path('/kaggle/input'),Path('/kaggle/working')
START=time.monotonic()
PIN='f055f4876db8b595196a60b0608a4d0829c09249b360003e034200b53dd91ad8'


def emit(*p):
    print('M23|'+'|'.join(map(str,p)),flush=True)


def run():
    src = next(p.parent for p in ROOT.rglob('sim_meta.parquet') if 'casmi26-sim-coconut-corpus' in p.parts)
    audit = json.loads((src/'manifest.json').read_text())
    assert audit['train_overlap']==audit['val_overlap']==0 and audit['n_total']==250000
    best=next(p for p in ROOT.rglob('fiora_timstof_best.pt') if 'casmi26-fiora-timstof-ft' in p.parts)
    with best.open('rb') as h:
        assert hashlib.file_digest(h,'sha256').hexdigest()==PIN
    asset=next(ROOT.rglob('fiora_OS_v1.0.0_state.pt')).parent.parent
    tag=f'cp{sys.version_info.major}{sys.version_info.minor}'
    wheel=next(p for p in ROOT.rglob('rdkit-2026.3.3-*.whl') if tag in p.name)
    deps=[str(p) for p in (asset/'wheels').glob('*.whl') if 'none-any' in p.name]
    subprocess.run([sys.executable,'-m','pip','install','-q','--no-index','--no-deps',str(wheel),*deps],
                   check=True,capture_output=True)
    p=next(p for p in ROOT.rglob('train.parquet') if 'mass-spectra' in str(p).lower())
    data=pd.read_parquet(p,columns=['collision_energy_ev'],filters=[('adduct','=','[M-H]-')])
    ce=np.concatenate([np.asarray(x if x is not None else [],np.float32).reshape(-1) for x in data.collision_energy_ev])
    ce=ce[np.isfinite(ce)&(ce>0)]
    assert len(ce)>0
    rng=np.random.default_rng(20261128)
    selected=rng.permutation(audit['n_total']).astype(np.int32)
    ce=np.clip(rng.choice(ce,audit['n_total']),10.,60.).astype(np.float16)
    dst=WORK/'sim_coconut_neg'
    dst.mkdir(exist_ok=True)
    end=time.time()+max(0,3*3600-(time.monotonic()-START))
    with tempfile.TemporaryDirectory(dir=WORK) as td:
        t=Path(td)
        path=t/'worker.py'
        path.write_text(WORKER)
        np.save(t/'idx.npy',selected); np.save(t/'ce.npy',ce)
        jobs=[]
        try:
            for gpu in (0,1):
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu))
                with (t/f'err{gpu}.log').open('w') as err:
                    args=[sys.executable,'-u',str(path),str(dst),str(t/'idx.npy'),str(t/'ce.npy'),
                          str(src/'sim_meta.parquet'),str(gpu),str(end)]
                    jobs.append(subprocess.Popen(args,env=env,stdout=subprocess.DEVNULL,stderr=err))
            next_rate=2000
            while True:
                rows=[json.loads((dst/f'progress{i}.json').read_text()) for i in (0,1)
                      if (dst/f'progress{i}.json').is_file()]
                n=sum(r['n'] for r in rows)
                if len(rows)==2 and n>=next_rate:
                    rate=n/max(.01,time.time()-max(r['ready'] for r in rows))
                    emit('NEG_SIM_RATE',f'n={n}',f'steady_mol_per_sec_2gpu={rate:.6f}')
                    next_rate=max(20000,(n//20000+1)*20000)
                states=[j.poll() for j in jobs]
                if all(s is not None for s in states) or time.time()>=end+120:
                    for i,rc in enumerate(states):
                        if rc not in (0,None):
                            lines=(t/f'err{i}.log').read_text().strip().splitlines()
                            emit('NEG_WORKER_ERROR',f'gpu={i}',lines[-1][:180] if lines else str(rc))
                    break
                time.sleep(15)
        finally:
            for j in jobs:
                if j.poll() is None:
                    j.terminate()
                    try: j.wait(timeout=15)
                    except subprocess.TimeoutExpired: j.kill(); j.wait()
            for i in (0,1):
                (dst/f'progress{i}.json').unlink(missing_ok=True)
    files=sorted(dst.glob('sim_neg_g*_s*.npz'))
    assert files,'No negative prediction shards completed'
    counts=[]
    for p in files:
        with np.load(p) as shard:
            counts.append(len(shard['src_idx']))
    n=sum(counts)
    assert 0<n<=200000
    fields={'src_idx':(np.int32,(n,)),'ce':(np.float16,(n,)),'mz':(np.float16,(n,64)),
            'it':(np.float16,(n,64)),'npeaks':(np.uint8,(n,))}
    arrays={k:np.lib.format.open_memmap(dst/f'sim_neg_{k}.npy',mode='w+',dtype=dt,shape=shape)
            for k,(dt,shape) in fields.items()}
    at=0
    for file,c in zip(files,counts):
        with np.load(file) as z:
            for k,v in arrays.items():
                v[at:at+c]=z[k]
        at+=c
    for a in arrays.values():
        a.flush()
    ids=arrays['src_idx']
    assert len(np.unique(ids))==n and np.all((ids>=0)&(ids<audit['n_total']))
    assert np.all((arrays['npeaks']>0)&(arrays['npeaks']<=64))
    assert np.array_equal(arrays['ce'],ce[ids])
    manifest=dict(n_total=n,source_rows=audit['n_total'],src_idx_unique=True,train_overlap=0,val_overlap=0,
                  fiora_sha256=PIN,adduct='[M-H]-',instrument='HCD',seed=20261128,
                  src_idx_reference='casmi26-sim-coconut-corpus/sim_coconut/sim_meta.parquet')
    (dst/'manifest.json').write_text(json.dumps(manifest,indent=2))
    size=sum(p.stat().st_size for p in dst.iterdir() if p.is_file())
    emit('NEG_SIM_DONE',f'n_total={n}',f'total_mb={size/1e6:.6f}',f'wall_min={(time.monotonic()-START)/60:.3f}')


run()
