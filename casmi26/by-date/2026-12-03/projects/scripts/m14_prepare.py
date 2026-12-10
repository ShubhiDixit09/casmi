import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

root, run = Path('/kaggle/input'), Path('/kaggle/working')
work = run/'work'
work.mkdir(exist_ok=True)
wheel = next(p for p in root.rglob('rdkit-2026.3.3-*.whl') if f'cp{sys.version_info.major}{sys.version_info.minor}' in p.name)
subprocess.run([sys.executable,'-m','pip','install','-q','--no-index','--no-deps',str(wheel)],check=True,capture_output=True)
code = next(p.parent.parent for p in root.rglob('traindata.py') if 'casmi26-v3-models' in p.parts)
sys.path.insert(0,str(code))
from casmi import chem

pool = next(p.parent for p in root.rglob('pool_meta.parquet') if 'casmi26-v2-pool' in p.parts)
fold0 = next(root.rglob('fpnet_fold0.pt'))
holdout = next(root.rglob('val_split_v2.json'))
split = json.loads(holdout.read_text())
held = set().union(*(split[k] for k in ('np_examples','coconut','excluded_aliases')))
st = pd.read_parquet(pool/'train_structs.parquet',columns=['sid','inchikey14','key'])
assert np.array_equal(st.sid,np.arange(len(st)))
alias_keys = set(st.loc[st.inchikey14.isin(held),'key'])
published = pd.read_parquet(fold0.with_name('split.parquet')).set_index('sid')['fold']
st['fold'] = st.sid.map(published).fillna('train')
st.loc[st.inchikey14.isin(held)|st.key.isin(alias_keys),'fold'] = 'sim_hold'
st.loc[st.fold.ne('train'),['sid','fold']].to_parquet(work/'split.parquet',index=False)
assert not st.loc[st.fold.eq('train'),'inchikey14'].isin(held).any()
for name in ('train_structs.parquet','pool_meta.parquet','pool_fp.npy','fp_bits.npy'):
    (work/name).symlink_to(pool/name)
sim = next(root.rglob('sim_meta.parquet')).parent
sm = pd.read_parquet(sim/'sim_meta.parquet',columns=['inchikey14'])
assert sm.inchikey14.is_unique and not sm.inchikey14.isin(held).any()
assert np.array_equal(np.load(work/'fp_bits.npy'),np.load(fold0.with_name('fp_bits.npy')))
train = next(p for p in root.rglob('train.parquet') if 'mass-spectra' in str(p).lower())
parquet = pq.ParquetFile(train)
cols = ['inchikey14','adduct','ionization_mode','precursor_mz','collision_energy_ev','ingest_lib',
        'ms2_mzs','ms2_normalized_intensities']
sid = dict(zip(st.inchikey14,st.sid))
adducts, libraries = {}, {}
parts, offsets = [], [np.array([0],np.int64)]
cursor = 0


def convert(d, key, target, fn):
    enc = pc.dictionary_encode(d[key])
    for v in enc.dictionary.to_pylist():
        if v not in target:
            target[v] = fn(v)
    keys = np.asarray([target[v] for v in enc.dictionary.to_pylist()],np.int64)
    return keys[enc.indices.to_numpy(zero_copy_only=False)]


def list_stat(arr):
    offsets = arr.offsets.to_numpy()
    flat = np.asarray(pc.list_flatten(arr).to_numpy(zero_copy_only=False),np.float64)
    if len(flat) != offsets[-1]-offsets[0]:
        raise ValueError('unexpected null collision-energy list storage')
    good = np.isfinite(flat)
    finite = np.r_[0,np.cumsum(good,dtype=np.int64)]
    sums = np.r_[0,np.cumsum(np.where(good,flat,0.))]
    off = offsets-offsets[0]
    count = np.diff(finite[off])
    return np.divide(np.diff(sums[off]),count,out=np.full(len(arr),np.nan),where=count>0),count


with (work/'mz.bin').open('wb') as mz_out,(work/'it.bin').open('wb') as it_out:
    for batch in parquet.iter_batches(columns=cols,batch_size=32768):
        d = {name:batch.column(name) for name in cols}
        idx = pc.index_in(d['inchikey14'],value_set=pa.array(st.inchikey14)).fill_null(-1).to_numpy()
        prec = d['precursor_mz'].to_numpy(zero_copy_only=False)
        lm = pc.list_value_length(d['ms2_mzs']).fill_null(0).to_numpy()
        li = pc.list_value_length(d['ms2_normalized_intensities']).fill_null(0).to_numpy()
        selected = (idx>=0)&(lm>0)&(lm==li)&np.isfinite(prec)&(prec>0)
        if not selected.any():
            continue
        take = pa.array(selected)
        d = {k:pc.filter(v,take) for k,v in d.items()}
        lens = lm[selected]
        mz = np.asarray(pc.list_flatten(d['ms2_mzs']).to_numpy(zero_copy_only=False),np.float32)
        it = np.asarray(pc.list_flatten(d['ms2_normalized_intensities']).to_numpy(zero_copy_only=False),np.float32)
        assert len(mz)==len(it)==lens.sum()
        mz.tofile(mz_out)
        it.tofile(it_out)
        offsets.append(np.cumsum(lens,dtype=np.int64)+cursor)
        cursor += len(mz)
        energy = d['collision_energy_ev']
        if pa.types.is_list(energy.type) or pa.types.is_large_list(energy.type):
            ce, ce_n = list_stat(energy)
        else:
            ce = np.asarray(energy.to_numpy(zero_copy_only=False),np.float64)
            ce_n = np.isfinite(ce).astype(np.int64)
        for k in ('adduct','ionization_mode','ingest_lib'):
            d[k] = d[k].fill_null('')
        aix = convert(d,'adduct',adducts,chem.adduct_index)
        lib = convert(d,'ingest_lib',libraries,lambda s:len(libraries))
        mode = np.where(pc.starts_with(pc.utf8_lower(d['ionization_mode']),'pos').to_numpy(zero_copy_only=False),1,-1)
        parts.append(pd.DataFrame(dict(sid=idx[selected],adduct_ix=aix,mode=mode,precursor_mz=prec[selected],
                                       ce_mean=ce,ce_n=ce_n,lib=lib)))
np.save(work/'spec_off.npy',np.concatenate(offsets))
pd.concat(parts,ignore_index=True).to_parquet(work/'spec_meta.parquet',index=False)
for name in ('mz','it'):
    raw = work/f'{name}.bin'
    np.save(work/f'spec_{name}.npy',np.memmap(raw,dtype=np.float32,mode='r',shape=(cursor,)))
    raw.unlink()
report = {'code':str(code),'sim':str(sim),'fold0':str(fold0),'holdout':str(holdout),'train':str(train)}
(work/'m14_paths.json').write_text(json.dumps(report))
