import contextlib
import functools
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
START = time.monotonic()
LOG = sys.stdout
ELEMENTS = (6,1,7,8,15,16,9,17,35,53)


def emit(*fields):
    print('M12|'+'|'.join(map(str,fields)), file=LOG, flush=True)


class DataOnly(pickle.Unpickler):
    def find_class(self,module,name):
        raise pickle.UnpicklingError(f'Unexpected object {module}.{name}')


def parse(smiles, lo, hi, max_heavy):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumHeavyAtoms()>max_heavy:
        return None
    mass = CalcExactMolWt(mol)
    if not lo<=mass<=hi:
        return None
    key = Chem.MolToInchiKey(mol)[:14]
    return (mol,mass,key) if key else None


def coco_record(s):
    parsed = parse(s,100,1200,70)
    if parsed is None:
        return None
    mol, mass, key = parsed
    return mass,key,s,any(a.GetIsotope() for a in mol.GetAtoms())


@functools.lru_cache(maxsize=160_000)
def vt_smiles(i):
    return bytes(VT_SMILES[int(VT_OFF[i]):int(VT_OFF[i+1])])


@functools.lru_cache(maxsize=160_000)
def vt_key(i):
    mol = Chem.MolFromSmiles(vt_smiles(i).decode('ascii'))
    return Chem.MolToInchiKey(mol)[:14] if mol is not None else None


def novel(entry):
    mass, key, smiles, isotope = entry
    lo, hi = np.searchsorted(VT_MASS,[mass*(1-5e-6),mass*(1+5e-6)])
    candidates = VT_MASS[lo:hi]
    if isotope:
        ids = range(int(lo),int(hi))
    else:
        # Matching isotope-free compositions have equal exact mass up to rounding.
        pad = max(2e-5,float(np.spacing(np.asarray(mass,VT_MASS.dtype))))
        ids = lo+np.flatnonzero(np.abs(candidates-mass)<=pad)
    if not len(ids):
        return entry
    raw = smiles.encode('ascii')
    if any(vt_smiles(int(i)) == raw for i in ids):
        return None
    mol = Chem.MolFromSmiles(smiles)
    canonical = Chem.MolToSmiles(mol,isomericSmiles=False).encode('ascii')
    if not isotope and any(vt_smiles(int(i)) == canonical for i in ids):
        return None
    return None if any(vt_key(int(i)) == key for i in ids) else entry


def make_tier():
    start = time.monotonic()
    vt = next(p.parent for p in ROOT.rglob('vt_mass.npy') if 'casmi26-vt0' in p.parts)
    global VT_MASS,VT_OFF,VT_SMILES
    VT_MASS,VT_OFF,VT_SMILES = [np.load(vt/f'vt_{k}.npy',mmap_mode='r') for k in ('mass','off','smiles')]
    entries = [s for k,s in zip(COCO['keys'],COCO['smiles']) if k not in POOL_KEYS]
    assert len(entries)==47279,len(entries)
    with mp.get_context('fork').Pool(4) as workers:
        passed = [r for r in workers.imap_unordered(coco_record,entries,chunksize=64) if r and r[1] not in POOL_KEYS]
        ordered = sorted(passed)
        unique = sorted({r[1]:r for r in reversed(ordered)}.values())
        # Contiguous tasks share a process-local row-index cache for adjacent masses.
        result = []
        checked = 0
        try:
            for row in workers.imap(novel,unique,chunksize=32):
                checked += 1
                if row:
                    result.append(row)
        except TimeoutError as exc:
            raise TimeoutError(f'VT0 checked {checked}/{len(unique)} COCONUT identities') from exc
    packed = [r[2].encode('ascii') for r in result]
    with tempfile.TemporaryDirectory(dir=WORK) as folder:
        tier = Path(folder)/'coco_extra'
        tier.mkdir()
        np.save(tier/'coco_mass.npy',np.asarray([r[0] for r in result],np.float64))
        np.save(tier/'coco_off.npy',np.r_[np.int64(0),np.cumsum([len(s) for s in packed],dtype=np.int64)])
        np.save(tier/'coco_smiles.npy',np.frombuffer(b''.join(packed),np.uint8))
        size = sum(p.stat().st_size for p in tier.iterdir())
        tier.replace(WORK/'coco_extra')
    emit('COCO_EXTRA',f'outside_pool={len(entries)}',f'after_filter={len(passed)}',
         f'outside_pool_and_vt0={len(result)}',f'total_mb={size/1e6:.6f}',f'secs={time.monotonic()-start:.2f}')


def sample_record(s):
    parsed = parse(s,120,850,50)
    if parsed is None:
        return None
    mol, _, key = parsed
    if key in TRAIN_KEYS or any(a.GetAtomicNum() not in ELEMENTS for a in mol.GetAtoms()):
        return None
    return key,s


def targets(s):
    mol = Chem.AddHs(Chem.MolFromSmiles(s))
    counts = np.bincount([a.GetAtomicNum() for a in mol.GetAtoms()],minlength=54)
    return np.packbits(chem.raw_fingerprint(s)[BITS]),np.log1p(counts[list(ELEMENTS)]).astype(np.float32)


def pilot():
    start = time.monotonic()
    deadline = min(start+360,START+462)
    train = next(p for p in ROOT.rglob('train.parquet') if 'mass-spectra' in str(p).lower())
    global TRAIN_KEYS
    TRAIN_KEYS = set(pd.read_parquet(train,columns=['inchikey14']).inchikey14)
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    gl = next(p.parent for p in ROOT.rglob('gl_runner.py') if 'casmi26-glacier' in p.parts)
    ice = next(p.parent for p in ROOT.rglob('ice_runner.py') if 'casmi26-iceberg' in p.parts)
    with tempfile.TemporaryDirectory(dir=WORK) as folder:
        tmp = Path(folder)
        site = tmp/'site'
        wheels = []
        bundled = sorted(p for p in (ice/'wheels').iterdir() if p.name.endswith(('.whl','.whl.ice')))
        for p in bundled:
            if not p.name.startswith('rdkit'):
                dst = tmp/p.name.removesuffix('.ice')
                shutil.copyfile(p,dst)
                wheels.append(str(dst))
        wheels.append(str(next(p for p in ROOT.rglob('rdkit-2025.3.6-*.whl') if tag in p.name)))
        install = subprocess.Popen([sys.executable,'-m','pip','install','-q','--no-index','--no-deps',
                                    '--no-compile','--target',str(site),*wheels],stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL)
        try:
            chosen = {}
            rng = np.random.default_rng(12026)
            order = rng.permutation(len(COCO['keys']))
            with mp.get_context('fork').Pool(4) as workers:
                for first in range(0,len(order),2400):
                    selected = [COCO['smiles'][i] for i in order[first:first+2400] if COCO['keys'][i] not in TRAIN_KEYS
                                and 120<=COCO_MASS[i]<=850]
                    for row in workers.imap(sample_record,selected,chunksize=32):
                        if row:
                            chosen.setdefault(*row)
                    if len(chosen)>=1000:
                        break
                assert len(chosen)>=1000,len(chosen)
                smiles = list(chosen.values())[:1000]
                y = workers.map(targets,smiles,chunksize=32)
            assert install.wait(timeout=max(1,deadline-time.monotonic()))==0
        finally:
            if install.poll() is None:
                install.kill()
                install.wait()
        (site/'.ice_site_ok').write_text('\n'.join(p.name for p in bundled))
        worker = tmp/'sim_worker.py'
        worker.write_text(SIM_WORKER)
        for i in (0,1):
            (tmp/f'in{i}.json').write_text(json.dumps(smiles[i*500:(i+1)*500]))
        wall_start = time.monotonic()
        jobs = []
        try:
            for i in (0,1):
                env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(i),CUBLAS_WORKSPACE_CONFIG=':4096:8')
                log = tmp/f'err{i}.log'
                with log.open('w') as error:
                    jobs.append(subprocess.Popen([sys.executable,str(worker),str(gl),str(site),str(tmp/f'in{i}.json'),
                                                 str(tmp/f'out{i}.npz'),str(ice/'wheels'),
                                                 str(time.time()+max(1,deadline-time.monotonic()-4))],
                                                 stdout=subprocess.DEVNULL,stderr=error,env=env))
            for i,job in enumerate(jobs):
                if job.wait(timeout=max(1,deadline-time.monotonic())):
                    message = (tmp/f'err{i}.log').read_text().strip().splitlines()
                    raise RuntimeError(f'GPU {i}: '+(message[-1] if message else f'exit {job.returncode}'))
            wall = time.monotonic()-wall_start
        finally:
            for job in jobs:
                if job.poll() is None:
                    job.kill()
                    job.wait()
        parts = [np.load(tmp/f'out{i}.npz') for i in (0,1)]
        assert all(int(p['gpus'])==1 for p in parts)
        index = np.concatenate([p['idx']+500*i for i,p in enumerate(parts)])
        n = len(index)
        assert n>0
        fp = np.stack([y[i][0] for i in index])
        elements = np.stack([y[i][1] for i in index])
        assert fp.shape==(n,1279) and elements.shape==(n,10)
        mz = np.concatenate([p['mz'].reshape(-1,64) for p in parts])
        intensity = np.concatenate([p['intensity'].reshape(-1,64) for p in parts])
        shard = WORK/'coco_sim_1k.npz'
        np.savez_compressed(shard,fp_targets=fp,element_log1p=elements,mz=mz,intensity=intensity,
                            smiles=np.asarray(smiles)[index])
        size = shard.stat().st_size
        emit('SIM_PILOT',f'n_ok={n}',f'wall_s_2gpu={wall:.3f}',f'spec_per_sec_2gpu={n/wall:.6f}',
             f'mb_per_1k={size*1000/n/1e6:.6f}',f'proj_300k_2gpu_min={300000*wall/n/60:.6f}',
             f'proj_300k_gb={size*300000/n/1e9:.6f}',f'bytes={size}')


def guarded(label, fn, timeout):
    def expired(signum, frame):
        raise TimeoutError(f'{timeout:.0f}s phase budget')
    signal.signal(signal.SIGALRM,expired)
    signal.setitimer(signal.ITIMER_REAL,timeout)
    try:
        fn()
    except Exception as exc:
        frame = traceback.extract_tb(exc.__traceback__)[-1]
        emit(label,'ERROR',type(exc).__name__,str(exc).replace('\n',' ')[:190],f'{frame.name}:{frame.lineno}')
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)


try:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
        wheel = next(p for p in ROOT.rglob('rdkit-2026.3.3-*.whl') if tag in p.name)
        subprocess.run([sys.executable,'-m','pip','install','-q','--no-index','--no-deps',str(wheel)],
                       check=True,capture_output=True)
        code = next(p for p in ROOT.rglob('chem.py') if 'casmi26-v3-models' in p.parts)
        sys.path.insert(0,str(code.parent.parent))
        from casmi import chem
        from rdkit import Chem,RDLogger
        from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
        RDLogger.DisableLog('rdApp.*')
        pool = next(p for p in ROOT.rglob('pool_meta.parquet') if 'casmi26-v2-pool' in p.parts)
        POOL_KEYS = set(pd.read_parquet(pool,columns=['key']).key)
        BITS = np.load(pool.with_name('fp_bits.npy'))
        assert len(BITS)==10226
        bank = next(p.parent for p in ROOT.rglob('coco_meta.pkl') if 'casmi26-o-coconut-bank' in p.parts)
        with (bank/'coco_meta.pkl').open('rb') as stream:
            COCO = DataOnly(stream).load()
        COCO_MASS = np.load(bank/'coco_mass.npy',mmap_mode='r')
        ctx = mp.get_context('fork')
        sim = ctx.Process(target=guarded,args=('SIM_PILOT',pilot,360))
        sim.start()
        try:
            guarded('COCO_EXTRA',make_tier,360)
            sim.join(timeout=max(1,465-(time.monotonic()-START)))
            if sim.exitcode not in (None,0):
                emit('SIM_PILOT','ERROR',f'exit={sim.exitcode}')
        finally:
            if sim.is_alive():
                sim.terminate()
                sim.join()
                emit('SIM_PILOT','ERROR','global deadline')
except Exception as exc:
    frame = traceback.extract_tb(exc.__traceback__)[-1]
    emit('STARTUP','ERROR',type(exc).__name__,str(exc).replace('\n',' ')[:190],f'{frame.name}:{frame.lineno}')
finally:
    emit('RUNTIME',f'{time.monotonic()-START:.2f}s')
