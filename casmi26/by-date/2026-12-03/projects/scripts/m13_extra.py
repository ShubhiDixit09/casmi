start = time.monotonic()
pool = next(p for p in ROOT.rglob('pool_meta.parquet') if 'casmi26-v2-pool' in p.parts)
keys = set(pd.read_parquet(pool,columns=['key']).key)
entries = [s for k,s in zip(COCO['keys'],COCO['smiles']) if k not in keys]
with mp.get_context('fork').Pool(4) as workers:
    passed = sorted(r for r in workers.imap_unordered(coco_record,entries,chunksize=64) if r and r[1] not in keys)
rows = sorted({r[1]:r for r in reversed(passed)}.values())
prior = np.load(next(ROOT.rglob('vt_lp_e1.npy')),mmap_mode='r')
sample = np.random.default_rng(20261127).choice(len(prior), min(len(prior),1_000_000), replace=False)
values = np.asarray(prior[np.sort(sample)],dtype=np.float64).reshape(-1)
finite = np.sort(values[np.isfinite(values)])
assert len(finite)>0,'VT LP prior sample has no finite values'
q = .9*(len(finite)-1)
i = int(q)
lo, hi = float(finite[i]), float(finite[min(i+1,len(finite)-1)])
p90 = lo+(hi-lo)*(q-i)
assert __import__('math').isfinite(p90)
lp = np.float16(max(0.,min(4.,p90)))
raw = [r[2].encode('ascii') for r in rows]
with tempfile.TemporaryDirectory(dir=WORK) as tmp:
    out = Path(tmp)/'coco_extra'
    out.mkdir()
    np.save(out/'coco_mass.npy',np.asarray([r[0] for r in rows],np.float64))
    np.save(out/'coco_off.npy',np.r_[np.int64(0),np.cumsum([len(s) for s in raw],dtype=np.int64)])
    np.save(out/'coco_smiles.npy',np.frombuffer(b''.join(raw),np.uint8))
    np.save(out/'coco_lp.npy',np.full(len(rows),lp,np.float16))
    assert np.isfinite(np.load(out/'coco_lp.npy')).all()
    size = sum(p.stat().st_size for p in out.iterdir())
    out.replace(WORK/'coco_extra')
emit('COCO_EXTRA',f'n_rows={len(rows)}',f'lp_val={float(lp):.6f}',f'total_mb={size/1e6:.6f}',f'secs={time.monotonic()-start:.2f}')
