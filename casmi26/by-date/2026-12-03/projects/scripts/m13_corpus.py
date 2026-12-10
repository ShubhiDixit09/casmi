def candidate(smiles):
    parsed = parse(smiles,120,850,50)
    if parsed is None:
        return None
    mol,mass,key = parsed
    if key in EXCLUDED or any(a.GetAtomicNum() not in ELEMENTS for a in mol.GetAtoms()):
        return None
    return key,smiles,mass


def checkpoint_keys(shards):
    seen = set()
    for p in sorted(shards.glob('sim_peaks_g*_s*.npz')):
        with np.load(p) as data:
            keys = data['inchikey14'].tolist()
        if len(set(keys))!=len(keys) or seen.intersection(keys) or EXCLUDED.intersection(keys):
            raise ValueError(f'invalid resume shard {p.name}')
        seen.update(keys)
    return seen


def run_corpus():
    global EXCLUDED
    dst = WORK/'sim_coconut'
    dst.mkdir(exist_ok=True)
    train_path = next(p for p in ROOT.rglob('train.parquet') if 'mass-spectra' in str(p).lower())
    train = set(pd.read_parquet(train_path,columns=['inchikey14']).inchikey14.dropna())
    val_split = next(ROOT.rglob('val_split_v2.json'))
    val_data = json.loads(val_split.read_text())
    assert len(val_data['np_examples'])==250 and len(val_data['coconut'])==500
    val = set().union(*(val_data[k] for k in ('np_examples','coconut','excluded_aliases')))
    EXCLUDED = train | val
    for result in ROOT.rglob('sim_peaks_g*_s*.npz'):
        if 'casmi26-sim-coconut-corpus' in result.parts and not (dst/result.name).exists():
            shutil.copyfile(result,dst/result.name)
    previous = checkpoint_keys(dst)
    assert len(previous)<=250000
    ids = np.random.default_rng(20261127).permutation(len(COCO['keys']))
    candidates = [COCO['smiles'][i] for i in ids if COCO['keys'][i] not in EXCLUDED and
                  119.9999<=COCO_MASS[i]<=850.0001]
    unique = {}
    if len(previous)<250000:
        with mp.get_context('fork').Pool(4) as workers:
            for row in workers.imap(candidate,candidates,chunksize=128):
                if row and row[0] not in previous:
                    unique.setdefault(row[0],row)
                if len(unique)+len(previous)>=250000:
                    break
    rows = list(unique.values())
    deadline = time.time()+max(0,4.4*3600-(time.monotonic()-START))
    ice = next(p.parent for p in ROOT.rglob('ice_runner.py') if 'casmi26-iceberg' in p.parts)
    gl = next(p.parent for p in ROOT.rglob('gl_runner.py') if 'casmi26-glacier' in p.parts)
    with tempfile.TemporaryDirectory(dir=WORK) as folder:
        tmp = Path(folder)
        site = tmp/'site'
        bundled = sorted(p for p in (ice/'wheels').iterdir() if p.name.endswith(('.whl','.whl.ice')))
        wheels = []
        for p in bundled:
            if not p.name.startswith('rdkit'):
                wheel = tmp/p.name.removesuffix('.ice')
                shutil.copyfile(p,wheel)
                wheels.append(str(wheel))
        wheels.append(str(next(p for p in ROOT.rglob('rdkit-2025.3.6-*.whl') if tag in p.name)))
        subprocess.run([sys.executable,'-m','pip','install','-q','--no-index','--no-deps',
                        '--no-compile','--target',str(site),*wheels],check=True,capture_output=True)
        (site/'.ice_site_ok').write_text('\n'.join(p.name for p in bundled))
        worker = tmp/'worker.py'
        worker.write_text(SIM_WORKER)
        jobs = []
        limit = 2000
        reported_errors = set()
        try:
            for i in (0,1):
                p = tmp/f'in{i}.json'
                p.write_text(json.dumps(rows[i::2],separators=(',',':')))
                env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(i),CUBLAS_WORKSPACE_CONFIG=':4096:8')
                with (tmp/f'err{i}.log').open('w') as err:
                    jobs.append(subprocess.Popen([sys.executable,str(worker),str(gl),str(site),str(p),str(dst),
                                                  str(ice/'wheels'),str(deadline),str(i)],
                                                 env=env,stdout=subprocess.DEVNULL,stderr=err))
            while True:
                counts = []
                for i in (0,1):
                    p = dst/f'progress_g{i}.json'
                    if p.exists():
                        counts.append(json.loads(p.read_text()))
                n = sum(c['n'] for c in counts)
                if len(counts)==2 and n>=limit:
                    elapsed = time.time()-max(c['ready'] for c in counts)
                    emit('SIM_RATE',f'n={n}',f'steady_spec_per_sec_2gpu={n/max(.01,elapsed):.6f}')
                    limit = max(20000,((n//20000)+1)*20000)
                rc = [j.poll() for j in jobs]
                if any(c not in (0,None) for c in rc):
                    for i,c in enumerate(rc):
                        if c not in (0,None) and i not in reported_errors:
                            reported_errors.add(i)
                            lines = (tmp/f'err{i}.log').read_text().strip().splitlines()
                            emit('WORKER_ERROR',f'gpu={i}',lines[-1][:170] if lines else f'exit={c}')
                if all(c is not None for c in rc) or time.time()>deadline+120:
                    break
                time.sleep(20)
        finally:
            for j in jobs:
                if j.poll() is None:
                    j.terminate()
                    try:
                        j.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        j.kill()
                        j.wait()
            for i in (0,1):
                (dst/f'progress_g{i}.json').unlink(missing_ok=True)
    keys = checkpoint_keys(dst)
    n = len(keys)
    assert n>0,'No valid simulation shards'
    assert not train.intersection(keys) and not val.intersection(keys)
    shards = sorted(dst.glob('sim_peaks_g*_s*.npz'))
    with tempfile.TemporaryDirectory(dir=WORK) as folder:
        out = Path(folder)
        mz = np.lib.format.open_memmap(out/'sim_mz.npy',mode='w+',dtype=np.float16,shape=(n,64))
        it = np.lib.format.open_memmap(out/'sim_it.npy',mode='w+',dtype=np.float16,shape=(n,64))
        fp = np.lib.format.open_memmap(out/'sim_fp_sel.npy',mode='w+',dtype=np.uint8,shape=(n,1279))
        el = np.lib.format.open_memmap(out/'sim_el.npy',mode='w+',dtype=np.float32,shape=(n,10))
        frames = []
        start = 0
        with mp.get_context('fork').Pool(4) as workers:
            for path in shards:
                with np.load(path) as shard:
                    meta = {c:shard[c] for c in ('inchikey14','smiles','exact_mass','n_peaks')}
                    end = start+len(meta['inchikey14'])
                    mz[start:end],it[start:end] = shard['mz'],shard['it']
                for i,(f,e) in enumerate(workers.imap(targets,meta['smiles'].tolist(),chunksize=64),start):
                    fp[i],el[i] = f,e
                frames.append(pd.DataFrame(meta))
                start = end
        assert start==n
        for a in (mz,it,fp,el):
            a.flush()
        pd.concat(frames,ignore_index=True).to_parquet(out/'sim_meta.parquet',index=False)
        manifest = dict(n_total=n,train_overlap=0,val_overlap=0,train_keys=len(train),val_keys=len(val),
                        candidate_cap=250000,adduct='[M+H]+',instrument='QTOF',ce_ev=20,
                        fp_bit_indices_sha256=__import__('hashlib').sha256(BITS.tobytes()).hexdigest(),
                        elements=['C','H','N','O','P','S','F','Cl','Br','I'],
                        checkpoint_sha256='9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12')
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
        for p in sorted(out.iterdir(),key=lambda p:p.name=='manifest.json'):
            p.replace(dst/p.name)
    size = sum(p.stat().st_size for p in dst.iterdir() if p.is_file())
    emit('SIM_CORPUS_DONE',f'n_total={n}','val_overlap=0',f'total_mb={size/1e6:.6f}',
         f'wall_min={(time.monotonic()-START)/60:.2f}')


run_corpus()
