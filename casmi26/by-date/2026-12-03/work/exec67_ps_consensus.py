def ps_consensus(rows):
    """rows: [(precursor_mz, mzs, intensities)] of one structure and adduct -> (precursor, mz[], unit-norm sqrt weights[]) or None"""
    prec = float(np.median([r[0] for r in rows]))
    acc = {}
    for _, mz, it in rows:
        mz = np.asarray(mz, np.float64)
        it = np.asarray(it, np.float64)
        ok = (mz < prec - 1.5) & (it > 0)
        if not ok.any():
            continue
        mz, it = (mz[ok], np.sqrt(it[ok] / it[ok].max()))
        for b, v in zip(np.round(mz / 0.01).astype(np.int64), it):
            acc[b] = acc.get(b, 0.0) + float(v)
    if len(acc) < 3:
        return None
    b = np.array(sorted(acc))
    v = np.array([acc[x] for x in b])
    keep = np.sort(np.argsort(-v)[:PS_TOPK])
    b, v = (b[keep], v[keep])
    return (prec, b * 0.01, v / np.linalg.norm(v))