def _gl_spec(r):
    mz, it = np.asarray(r.ms2_mzs, float), np.asarray(r.ms2_normalized_intensities, float)
    prec = float(r.precursor_mz)
    valid = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
    if not np.isfinite(prec) or prec <= 0 or valid.sum() < 3:
        return None
    energy = getattr(r, 'collision_energy_ev', None)
    e = np.asarray(energy if energy is not None else [], float).reshape(-1)
    return dict(mz=mz[valid].tolist(), it=it[valid].tolist(), prec=prec,
                adduct='[M+H]+', mode='positive', instrument=str(getattr(r,'instrument_type','')),
                ce_ev=e[np.isfinite(e)].tolist(), ce_orig=str(getattr(r,'collision_energy_orig','')),
                ce_units=str(getattr(r,'collision_energy_orig_units','')))


def _vt_glacier_rerank(R, test, strat, is_rerun, w_gl=0.75, kn=20, budget_s=900., session_end_h=8.60):
    import signal
    import tempfile
    import pyarrow.parquet as pq
    from pathlib import Path
    start = time.monotonic()
    request, updates = {}, {}
    err, scored, seconds, moved = 0, 0, 0., 0
    try:
        eligible = set(R) if strat is None else set(R) & set(strat)
        required = ['molecule_id','adduct','ms2_mzs','ms2_normalized_intensities','precursor_mz']
        optional = ['collision_energy_ev','collision_energy_orig','collision_energy_orig_units','instrument_type']
        names = pq.ParquetFile(test).schema_arrow.names
        frame = pd.read_parquet(test, columns=required+[c for c in optional if c in names],
                                filters=[('adduct','=','[M+H]+')])
        for r in frame.itertuples(index=False):
            mid = str(r.molecule_id)
            if mid in eligible and len(R[mid]['smiles']) >= 2:
                spec = _gl_spec(r)
                if spec is not None:
                    request.setdefault(mid, dict(smiles=R[mid]['smiles'][:kn], spectra=[]))['spectra'].append(spec)
        if request:
            t0 = globals().get('NB_T0')
            elapsed = time.time() - float(t0) if t0 else 0.
            timeout = min(budget_s, max(60., session_end_h*3600-elapsed))
            with tempfile.TemporaryDirectory(dir='/kaggle/working') as folder:
                folder = Path(folder)
                worker, inp, out = [folder/name for name in ('vt_glacier_worker.py','in.json','out.json')]
                worker.write_text(_VT_GL_WORKER)
                inp.write_text(json.dumps(request, allow_nan=False, separators=(',',':')))
                with subprocess.Popen([sys.executable,str(worker),str(inp),str(out),str(timeout)],
                                      start_new_session=True, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.PIPE, text=True) as process:
                    try:
                        _, stderr = process.communicate(timeout=timeout)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.communicate()
                        raise
                    if process.returncode:
                        raise RuntimeError((stderr.strip().splitlines() or ['GLACIER worker failed'])[-1])
                scores = json.loads(out.read_text())
                seconds = float(out.with_suffix('.time').read_text())
            for mid, req in request.items():
                d = R[mid]
                n = len(req['smiles'])
                gl = np.asarray(scores.get(mid, []), np.float64)
                finite = np.isfinite(gl)
                scored += int(finite.sum())
                if len(gl) != n or finite.sum() < 2:
                    err += 1
                    continue
                z = np.zeros(n)
                v = gl[finite]
                z[finite] = (v-v.mean())/max(v.std(), 1e-8)
                base = d.get('sn') or []
                if len(base) < n:
                    base = d['s']
                comb = np.asarray(base[:n], np.float64)+w_gl*z
                order = np.argsort(-comb, kind='stable')
                change = dict(d)
                for field in ('smiles','keys','fz','prior','pc','s','nb'):
                    vals = d.get(field)
                    if vals is not None and len(vals) >= n:
                        change[field] = [vals[i] for i in order]+vals[n:]
                change['sn'] = [float(comb[i]) for i in order]+(d.get('sn') or d['s'])[n:]
                moved += int(order[0] != 0)
                updates[mid] = change
        if not is_rerun:
            assert updates and err == 0, f'GLACIER commit check: reranked {len(updates)}, errors {err}'
        if err:
            raise RuntimeError(f'{err} incomplete molecule scores')
        R.update(updates)
    except Exception as exc:
        if not is_rerun:
            raise
        print(f'[vt-glacier] warning: {type(exc).__name__}: {str(exc).splitlines()[0]}', flush=True)
        return
    print(f'[vt-glacier] reranked {len(updates)}/{len(request)} (err={err}), top1_moved={moved}, '
          f'kn={kn}, w_gl={w_gl}, ms_per_cand={1000*seconds/max(scored,1):.3f}, total_s={time.monotonic()-start:.1f}', flush=True)
