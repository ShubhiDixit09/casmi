import contextlib
import functools
import hashlib
import io
import json
import multiprocessing as mp
import os
import pickle
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT, WORK = Path('/kaggle/input'), Path('/kaggle/working')
LOG = sys.stdout
START = time.monotonic()


def emit(*parts):
    print('M11|'+'|'.join(map(str,parts)),file=LOG,flush=True)


class DataOnly(pickle.Unpickler):
    def find_class(self,module,name):
        raise pickle.UnpicklingError(f'Unexpected object {module}.{name}')


def structure(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None, None
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
    return mol, chem.score_key(smiles), CalcExactMolWt(mol)


def coco_key(s):
    _, key, mass = structure(s)
    return (key,mass,s) if key and key not in POOL_KEYS else None


@functools.lru_cache(maxsize=100_000)
def vt_key(i):
    raw = bytes(VT_SMILES[int(VT_OFF[i]):int(VT_OFF[i+1])]).decode('ascii')
    return chem.score_key(raw)


def outside_vt(e):
    key, mass, _ = e
    lo, hi = np.searchsorted(VT_MASS,[mass*(1-5e-6),mass*(1+5e-6)])
    # Identical compositions reproduce exact mass within the bank's stored precision.
    exact = np.flatnonzero(np.abs(VT_MASS[lo:hi]-mass)<=2e-5)+lo
    return None if any(vt_key(int(i))==key for i in exact) else e


def make_tier():
    start = time.monotonic()
    entries = [str(s) for k,s in zip(COCO['keys'],COCO['smiles']) if k not in POOL_KEYS]
    assert len(entries)==47279,len(entries)
    with mp.get_context('fork').Pool(4) as workers:
        try:
            values = workers.map_async(coco_key,entries,chunksize=64).get(timeout=116)
        except mp.TimeoutError as exc:
            raise TimeoutError('COCONUT score keys exceeded phase budget') from exc
        unique = {v[0]:v for v in values if v is not None}
        ordered = sorted(unique.values(),key=lambda e:(e[1],e[2]))
        try:
            keep = workers.map_async(outside_vt,ordered,chunksize=64).get(timeout=max(1,117-(time.monotonic()-start)))
        except mp.TimeoutError as exc:
            raise TimeoutError(f'VT0 score keys exceeded budget after {len(ordered)} COCONUT keys') from exc
    new = [v for v in keep if v is not None]
    raw = [v[2].encode('ascii') for v in new]
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        folder = Path(tmp)/'coco_extra'
        folder.mkdir()
        np.save(folder/'coco_mass.npy',np.asarray([v[1] for v in new],np.float64))
        np.save(folder/'coco_off.npy',np.r_[np.int64(0),np.cumsum([len(s) for s in raw],dtype=np.int64)])
        np.save(folder/'coco_smiles.npy',np.frombuffer(b''.join(raw),np.uint8))
        size = sum(f.stat().st_size for f in folder.iterdir())
        folder.replace(WORK/'coco_extra')
    emit('COCO_EXTRA',f'outside_pool={len(entries)}',f'outside_pool_and_vt0={len(new)}',
         f'total_mb={size/1e6:.6f}',f'secs={time.monotonic()-start:.2f}')


def fp_input(r):
    prec = float(r.precursor_mz)
    if not np.isfinite(prec) or prec<=0 or len(r.ms2_mzs)<3:
        return None
    e = np.asarray(r.collision_energy_ev if r.collision_energy_ev is not None else [],float).reshape(-1)
    ce = e[np.isfinite(e)]
    pm, pi = fpnet.prep_peaks(r.ms2_mzs,r.ms2_normalized_intensities,prec)
    if len(pm)<3:
        return None
    return dict(mz=pm,it=pi,prec=prec,adduct_ix=chem.adduct_index(r.adduct),
                ce=float(ce.mean()) if len(ce) else 0.,ce_known=float(bool(len(ce))),
                n_merged=1,mode=1. if r.adduct.endswith('+') else -1.)


def evaluate_fold():
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(1)
    holdout = next(ROOT.rglob('val_split_v2.json')).parent
    split = json.loads((holdout/'val_split_v2.json').read_text())
    assert len(split['np_examples'])==250 and len(split['coconut'])==500
    wanted = set(split['np_examples'])|set(split['coconut'])
    st = pd.read_parquet(POOL_FILE.with_name('train_structs.parquet'),columns=['sid','inchikey14','key'])
    identities = st.set_index('inchikey14')
    fold0 = next(ROOT.rglob('fpnet_fold0.pt'))
    assignments = pd.read_parquet(fold0.with_name('split.parquet')).set_index('sid')['fold']
    counts = {k:(str(assignments.get(identities.loc[k,'sid'],'train')) if k in identities.index else 'unknown') for k in wanted}
    frame = pd.read_parquet(PARQUET,columns=['inchikey14','ingest_lib','adduct','precursor_mz',
                            'ms2_mzs','ms2_normalized_intensities','collision_energy_ev'],
                            filters=[('inchikey14','in',sorted(wanted)),('adduct','in',['[M+H]+','[M-H]-'])])
    queries = {}
    for r in frame.itertuples(index=False):
        k = r.inchikey14
        priority = (r.ingest_lib=='enveda-np-examples',len(r.ms2_mzs))
        if k not in queries or priority>queries[k][0]:
            item = fp_input(r)
            if item:
                queries[k] = (priority,item,r.adduct)
    del frame
    packed = np.load(POOL_FILE.with_name('pool_fp.npy'),mmap_mode='r')
    mass = POOL.mass.to_numpy()
    pool_keys = POOL.key.to_numpy()
    is_coco = POOL.src.to_numpy()>=2
    model_dir = CODE.parent.parent.parent
    assert np.array_equal(BITS,np.load(fold0.with_name('fp_bits.npy')))
    models = [[model_dir/'fpnet_0.pt',model_dir/'fpnet_1.pt',fold0],[fold0],[holdout/'fpnet_v2_holdout.pt']]
    eligible = [k for k in sorted(wanted) if k in queries and k in identities.index]
    with torch.inference_mode():
        vectors = []
        for files in models:
            bank = fpnet.ModelBank(list(map(str,files)),device='cuda:1')
            vectors.append(np.concatenate([bank.logits_el([queries[k][1] for k in eligible[i:i+48]])[0]
                                           for i in range(0,len(eligible),48)]))
            del bank
    values = {}
    with threadpool_limits(limits=1,user_api='blas'):
        for i,k in enumerate(eligible):
            _,spec,adduct = queries[k]
            center = spec['prec']-(1.007276 if adduct=='[M+H]+' else -1.007276)
            lo, hi = np.searchsorted(mass,[center*(1-10e-6),center*(1+10e-6)])
            ids = np.arange(lo,hi)
            if k in coco_set:
                ids = ids[is_coco[ids]]
            truth = pool_keys[ids]==identities.loc[k,'key']
            ranks = np.zeros(3,np.int64)
            if len(ids) and truth.any():
                fp = np.unpackbits(packed[ids],axis=1)[:,:len(BITS)].astype(np.float32)
                logits = np.column_stack([v[i] for v in vectors]).astype(np.float32)
                best = np.argsort(-(fp@logits),axis=0,kind='stable')[:25]
                hits = truth[best]
                ranks = np.where(hits.any(0),hits.argmax(0)+1,0)
            values[k] = ranks
    def report(name, keys):
        present = [values[k] for k in keys if k in values]
        a = np.asarray(present,dtype=float).reshape(-1,3)
        inv = np.divide(1,a,out=np.zeros_like(a),where=a>0)
        metrics = [f'{label}={inv[:,j].mean():.6f},{(a[:,j]>0).mean():.6f}' if len(a) else f'{label}=nan,nan'
                   for j,label in enumerate(('v4g_bank','fold0_solo','v2_solo'))]
        emit('FOLD0_AUDIT',f'cohort={name}',f'n={len(a)}/{len(keys)}',*metrics,
             f"fold0_overlap={sum(counts[k]=='train' for k in keys)}/{len(keys)}",
             f"held_out={sum(counts[k] in ('np','hold') for k in keys)}",f"unknown={sum(counts[k]=='unknown' for k in keys)}")
    for name, keys in [('COCONUT',split['coconut']),('NP_EXAMPLES',split['np_examples']),('COMBINED',sorted(wanted))]:
        report(name,keys)
        if any(counts[k]=='train' for k in keys):
            report(name+'_FOLD0_UNSEEN',[k for k in keys if counts[k] in ('hold','np')])


def sim_target(s):
    mol, key, mass = structure(s)
    if mol is None or not key or key in TRAIN_KEYS or not 120<=mass<=1000:
        return None
    if any(a.GetAtomicNum() not in {1,6,7,8,9,15,16,17,35,53} for a in mol.GetAtoms()):
        return None
    return key,s


def sim_fp(s):
    fp = chem.raw_fingerprint(s)
    if fp is None:
        raise ValueError('fingerprint missing for a simulated structure')
    return np.packbits(fp[BITS])


def pilot():
    start = time.monotonic()
    deadline = min(start+60,START+279)
    gl = next(p.parent for p in ROOT.rglob('gl_runner.py') if 'casmi26-glacier' in p.parts)
    ice = next(p.parent for p in ROOT.rglob('ice_runner.py') if 'casmi26-iceberg' in p.parts)
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        tmp = Path(tmp)
        site, request, output = tmp/'site',tmp/'request.json',tmp/'pred.npz'
        wheel_paths = []
        for p in sorted((ice/'wheels').glob('*.whl*')):
            if not p.name.startswith('rdkit'):
                dest = tmp/p.name.removesuffix('.ice')
                shutil.copyfile(p,dest)
                wheel_paths.append(str(dest))
        wheel_paths.append(str(next(p for p in ROOT.rglob('rdkit-2025.3.6-*.whl') if TAG in p.name)))
        install = subprocess.Popen([sys.executable,'-m','pip','install','-q','--no-index','--no-deps',
                                    '--no-compile','--target',str(site),*wheel_paths],
                                   stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            indexes = np.random.default_rng(1126).permutation(len(COCO['keys']))
            with mp.get_context('fork').Pool(4) as workers:
                selected = {}
                for offset in range(0,len(indexes),2500):
                    ids = [i for i in indexes[offset:offset+2500] if COCO['keys'][i] not in TRAIN_KEYS and
                           120<=COCO_MASS[i]<=1000]
                    entries = [COCO['smiles'][i] for i in ids]
                    for v in workers.map_async(sim_target,entries,chunksize=32).get(timeout=max(1,deadline-time.monotonic()-30)):
                        if v is not None:
                            selected.setdefault(v[0],v)
                    if len(selected)>=2000:
                        break
            targets = list(selected.values())[:2000]
            assert len(targets)==2000
            assert install.wait(timeout=max(1,deadline-time.monotonic()-4))==0
        finally:
            if install.poll() is None:
                install.kill()
                install.wait()
        (site/'.ice_site_ok').write_text('ready')
        request.write_text(json.dumps([v[1] for v in targets]))
        runner = tmp/'sim_worker.py'
        runner.write_text(SIM_WORKER)
        env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8')
        job = subprocess.run([sys.executable,str(runner),str(gl),str(site),str(request),str(output),
                              str(ice/'wheels'),str(time.time()+max(1,deadline-time.monotonic()-4))],
                             capture_output=True,text=True,env=env,timeout=max(1,deadline-time.monotonic()))
        if job.returncode:
            raise RuntimeError((job.stderr.strip().splitlines() or ['simulation worker failed'])[-1])
        peaks = np.load(output)
        n = len(peaks['idx'])
        if not n:
            raise RuntimeError('GLACIER returned no spectra')
        dst = WORK/'coco_sim'
        dst.mkdir(exist_ok=True)
        with mp.get_context('fork').Pool(4) as workers:
            fps = workers.map_async(sim_fp,[targets[i][1] for i in peaks['idx']],chunksize=32)
            np.save(dst/'fp_targets.npy',np.stack(fps.get(timeout=max(1,deadline-time.monotonic()))))
        np.savez_compressed(dst/'peaks.npz',mz=peaks['mz'],intensity=peaks['intensity'])
        size = sum(p.stat().st_size for p in dst.iterdir())
        rate = n/float(peaks['seconds'])
        emit('SIM_PILOT',f'n_ok={n}',f'spec_per_sec_1gpu={rate:.6f}',f"gpus={int(peaks['gpus'])}",
             f'mb_per_2k={size*2000/n/1e6:.6f}',f'proj_350k_2gpu_min={350000/(2*60*rate):.6f}',
             f'proj_350k_gb={size*350000/n/1e9:.6f}',f'bytes={size}',f'wall_s={time.monotonic()-start:.2f}')


def guarded(name, fn, timeout):
    def expired(signum, frame):
        raise TimeoutError(f'{timeout}s phase budget')
    previous = signal.signal(signal.SIGALRM,expired)
    signal.setitimer(signal.ITIMER_REAL,timeout)
    try:
        fn()
    except Exception as exc:
        frame = traceback.extract_tb(exc.__traceback__)[-1]
        emit(name,'ERROR',type(exc).__name__,str(exc).replace('\n',' ')[:190],f'{frame.name}:{frame.lineno}')
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,previous)


try:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        TAG = f'cp{sys.version_info.major}{sys.version_info.minor}'
        wheel = next(p for p in ROOT.rglob('rdkit-2026.3.3-*.whl') if TAG in p.name)
        subprocess.run([sys.executable,'-m','pip','install','-q','--no-index','--no-deps',str(wheel)],
                       check=True,capture_output=True)
        CODE = next(p for p in ROOT.rglob('fpnet.py') if 'casmi26-v3-models' in p.parts)
        sys.path.insert(0,str(CODE.parent.parent))
        from casmi import chem,fpnet
        from rdkit import Chem,RDLogger
        RDLogger.DisableLog('rdApp.*')
        POOL_FILE = next(p for p in ROOT.rglob('pool_meta.parquet') if 'casmi26-v2-pool' in p.parts)
        POOL = pd.read_parquet(POOL_FILE,columns=['key','src','mass'])
        POOL_KEYS = set(POOL.key)
        BITS = np.load(POOL_FILE.with_name('fp_bits.npy'))
        assert len(BITS)==10226
        PARQUET = next(p for p in ROOT.rglob('train.parquet') if 'mass-spectra' in str(p).lower())
        tr = pd.read_parquet(POOL_FILE.with_name('train_structs.parquet'),columns=['inchikey14','key'])
        TRAIN_KEYS = set(tr.inchikey14)|set(tr.key)
        coco = next(p.parent for p in ROOT.rglob('coco_meta.pkl') if 'casmi26-o-coconut-bank' in p.parts)
        with (coco/'coco_meta.pkl').open('rb') as stream:
            COCO = DataOnly(stream).load()
        COCO_MASS = np.load(coco/'coco_mass.npy',mmap_mode='r')
        vt = next(p.parent for p in ROOT.rglob('vt_mass.npy') if 'casmi26-vt0' in p.parts)
        VT_MASS,VT_OFF,VT_SMILES = [np.load(vt/f'vt_{kind}.npy',mmap_mode='r') for kind in ('mass','off','smiles')]
        guarded('COCO_EXTRA',make_tier,120)
        try:
            holdout_dir = next(ROOT.rglob('val_split_v2.json')).parent
            coco_set = set(json.loads((holdout_dir/'val_split_v2.json').read_text())['coconut'])
        except StopIteration:
            coco_set = set()
        guarded('FOLD0_AUDIT',evaluate_fold,90)
        guarded('SIM_PILOT',pilot,min(60,max(1,281-(time.monotonic()-START))))
except Exception as exc:
    frame = traceback.extract_tb(exc.__traceback__)[-1]
    emit('STARTUP','ERROR',type(exc).__name__,str(exc).replace('\n',' ')[:190],f'{frame.name}:{frame.lineno}')
finally:
    emit('RUNTIME',f'{time.monotonic()-START:.2f}s')
