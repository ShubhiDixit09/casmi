# The notebook builder prepends the verified M12 GLACIER loader.
folder = Path(out)
gpu = int(sys.argv[7])
deadline = float(sys.argv[6])
rows = json.loads(Path(request).read_text())
prefix = f'sim_peaks_g{gpu}_s'
existing = list(folder.glob(prefix+'*.npz'))
shard = max((int(p.stem.split('_s')[-1]) for p in existing),default=-1)+1
count = 0
pending = []


def progress():
    p = folder/f'progress_g{gpu}.json'
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(n=count,ready=ready)))
    tmp.replace(p)


def flush():
    global shard
    if not pending:
        return
    key, smiles, mass, mz, it, lengths = zip(*pending)
    p = folder/f'{prefix}{shard}.npz'
    tmp = folder/f'.{prefix}{shard}.tmp.npz'
    np.savez_compressed(tmp,inchikey14=np.asarray(key),smiles=np.asarray(smiles),
                        exact_mass=np.asarray(mass,np.float64),mz=np.stack(mz),it=np.stack(it),
                        n_peaks=np.asarray(lengths,np.uint8))
    tmp.replace(p)
    pending.clear()
    shard += 1


ready = time.time()
progress()
for begin in range(0,len(rows),256):
    if time.time() >= deadline:
        break
    batch = rows[begin:begin+256]
    jobs = [(r[1],'[M+H]+','QTOF',20.) for r in batch]
    valid = {j for j in jobs if gl.smiles_ok(j[0])[0]}
    with torch.inference_mode():
        completed = pred.predict(valid,deadline)
    for (key,smiles,mass),job in zip(batch,jobs):
        p = pred.cache.get(job)
        if p is None:
            continue
        valid_peaks = np.flatnonzero(np.isfinite(p[0]) & np.isfinite(p[1]) & (p[0]>0) & (p[1]>0))
        ranked = valid_peaks[np.argsort(-p[1][valid_peaks],kind='stable')[:64]]
        if not len(ranked):
            continue
        order = ranked[np.argsort(p[0][ranked],kind='stable')]
        m, a = np.zeros(64,np.float16), np.zeros(64,np.float16)
        m[:len(order)] = p[0][order]
        a[:len(order)] = p[1][order]/p[1][order].max()
        pending.append((key,smiles,mass,m,a,len(order)))
        count += 1
        if len(pending)==10000:
            flush()
    progress()
    pred.cache.clear()
    pred.pcache.clear()
    gl._CANON.clear()
    if not completed:
        break
flush()
progress()
