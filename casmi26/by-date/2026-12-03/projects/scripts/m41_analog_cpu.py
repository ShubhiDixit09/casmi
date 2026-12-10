import json
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path('/kaggle/input')
RNG = np.random.default_rng(41026)
DELTAS = np.array([2.015650, 15.994915, 14.015650, 18.010565, 27.994915,
                   43.989829, 42.010565, 17.026549, 162.052824, 176.032088,
                   79.956815, 79.966331])
ADDUCT = {'[M+H]+': 1.007276, '[M-H]-': -1.007276}


def find(name, mount):
    return next(p for p in ROOT.rglob(name) if mount in p.parts)


def peaks(row):
    mz, it = np.asarray(row.ms2_mzs), np.asarray(row.ms2_normalized_intensities)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz > 0)
    indices = np.flatnonzero(ok)
    indices = indices[np.argsort(-it[indices], kind='stable')[:32]]
    intensity = np.sqrt(it[indices])
    return mz[indices], intensity / max(np.linalg.norm(intensity), 1e-12)


def cosine(q, n):
    mz, qi = q[2]
    nm, ni = n[2]
    diff = mz[:, None] - nm[None, :]
    hit = (np.abs(diff) <= .02) | (np.abs(diff - (q[0] - n[0])) <= .02)
    a, b = np.nonzero(hit)
    weight = qi[a] * ni[b]
    used_a, used_b, score = set(), set(), 0.
    for j in np.argsort(-weight):
        x, y = int(a[j]), int(b[j])
        if x not in used_a and y not in used_b:
            score += weight[j]
            used_a.add(x)
            used_b.add(y)
    return score, len(used_a)


def run():
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    wheel = next(p for p in ROOT.rglob('rdkit-2026.3.3-*.whl') if tag in p.name)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps',
                    '--no-index', str(wheel)], check=True)
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    @lru_cache(maxsize=60000)
    def structure(smi):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return '', None
        return Chem.MolToInchiKey(mol)[:14], generator.GetFingerprint(mol)

    split = json.loads(find('val_split_v2.json', 'casmi-fpnet-v2-holdout').read_text())
    held = {k for group in split.values() if isinstance(group, list)
            for k in group if isinstance(k, str) and len(k) == 14}
    assert held and set(split['np_examples']) <= held
    columns = ['inchikey14', 'adduct', 'precursor_mz', 'base_peak_intensity',
               'normalized_smiles', 'ms2_mzs', 'ms2_normalized_intensities']
    path = find('train.parquet', 'enveda-CASMI26-molecule-id-mass-spectra')
    import pyarrow.parquet as pq
    best = {}
    for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=16000):
        frame = batch.to_pandas().dropna(subset=columns[:5])
        frame = frame[frame.adduct.isin(ADDUCT)]
        for r in frame.sort_values('base_peak_intensity', ascending=False).itertuples(index=False):
            k = (r.inchikey14, r.adduct)
            old = best.get(k)
            if old is not None and old[4] >= r.base_peak_intensity:
                continue
            spec = peaks(r)
            if len(spec[0]) >= 3 and np.isfinite(r.precursor_mz):
                best[k] = (r.precursor_mz, r.normalized_smiles, spec, r.inchikey14,
                           r.base_peak_intensity, r.adduct)
    index = {}
    for ad in ADDUCT:
        rows = sorted((r for r in best.values() if r[5] == ad and r[3] not in held),
                      key=lambda r: r[0])
        index[ad] = (np.array([r[0] for r in rows]), rows)
    assert all(r[3] not in held for _, rows in index.values() for r in rows)
    # A structure-only catalogue is independent of the spectra used to retrieve
    # neighbors. VT0 alone omits known pool identities, starving the fit of positives.
    def catalogue_entry(smi):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            return rdMolDescriptors.CalcExactMolWt(mol), smi
        return None

    catalogue = sorted(e for s in {r[1] for r in best.values()}
                       if (e := catalogue_entry(s)) is not None)
    catalogue_mass = np.array([e[0] for e in catalogue])
    vt = find('vt_mass.npy', 'casmi26-vt0').parent
    mass, off, buf = (np.load(vt / f'vt_{k}.npy', mmap_mode='r')
                      for k in ('mass', 'off', 'smiles'))
    prior_file = vt / 'vt_npar.npy'
    prior = np.load(prior_file, mmap_mode='r') if prior_file.exists() else None

    def candidates(q):
        target = q[0] - ADDUCT[q[5]]
        lo, hi = np.searchsorted(mass, [target * (1-1e-5), target * (1+1e-5)])
        out = {}
        c_lo, c_hi = np.searchsorted(catalogue_mass, [target*(1-1e-5),target*(1+1e-5)])
        cat_rows = sorted(catalogue[c_lo:c_hi], key=lambda row: abs(row[0]-target))[:60]
        for cm, smi in cat_rows:
            k, fp = structure(smi)
            if k:
                error = abs(cm-target)/target*1e6
                out.setdefault(k,(fp,error,0.))
        ids = np.arange(lo, hi)
        route = np.log1p(np.asarray(prior[ids], float)) if prior is not None else np.zeros(len(ids))
        ppm = np.abs(mass[ids]-target) / target * 1e6
        for j in np.argsort(-(route-.1*ppm), kind='stable')[:600]:
            i = ids[j]
            smi = bytes(buf[off[i]:off[i+1]]).decode('ascii')
            k, fp = structure(smi)
            if k and k not in out:
                out[k] = (fp, float(ppm[j]), float(route[j]))
            if len(out) >= 200:
                break
        return dict(sorted(out.items(), key=lambda item: -(item[1][2]-.1*item[1][1]))[:200])

    def analog(q, pool, excluded):
        axis, rows = index[q[5]]
        neighbors, direct = [], 0.
        for step, delta in enumerate(np.r_[0., DELTAS, -DELTAS]):
            target = q[0]+delta
            lo, hi = np.searchsorted(axis, [target*(1-1e-5), target*(1+1e-5)])
            ids = np.arange(lo, hi)
            if len(ids) > 36:
                ids = ids[np.argsort(abs(axis[ids]-target))[:36]]
            for i in ids:
                n = rows[i]
                if n[3] == q[3] or n[3] in excluded:
                    continue
                score, count = cosine(q, n)
                if step == 0:
                    direct = max(direct, score)
                elif score >= .25 and count >= 3:
                    neighbors.append((score, count, step, n))
        neighbors.sort(key=lambda a: -a[0])
        features = {}
        if pool:
            keys = list(pool)
            fps = [pool[k][0] for k in keys]
            for score, count, step, n in neighbors[:12]:
                _, parent = structure(n[1])
                if parent is None:
                    continue
                sims = DataStructs.BulkTanimotoSimilarity(parent, fps)
                for j in np.argsort(-np.asarray(sims), kind='stable')[:20]:
                    sim, key = sims[j], keys[j]
                    if sim < .25:
                        continue
                    row = [score, count, pool[key][1], 1/(1+step), len(neighbors),
                           sim, pool[key][2]]
                    if key not in features or score*sim > features[key][0]*features[key][5]:
                        features[key] = row
        return direct, features

    train = [r for r in best.values() if r[3] not in held]
    RNG.shuffle(train)
    train = train[:6500]
    groups = np.array([r[3] for r in train])
    X, y = [], []
    for _, val in GroupKFold(5).split(train, groups=groups):
        blocked = set(groups[val])
        for j in val:
            q = train[j]
            pool = {key: entry for key, entry in candidates(q).items() if key not in held}
            _, feats = analog(q, pool, blocked)
            X.extend(feats.values())
            y.extend(k == q[3] for k in feats)
    assert any(y) and not all(y), 'Training retrieval produced no identity positives'
    model = lgb.LGBMClassifier(n_estimators=160, num_leaves=15, learning_rate=.05,
                               class_weight='balanced', random_state=41, verbosity=-1)
    model.fit(np.asarray(X), y)
    print(f'M41_ANALOG|FIT|queries={len(train)}|examples={len(y)}|positives={sum(y)}', flush=True)

    def replay(order, feats, direct):
        if direct >= .80 or not feats:
            return order
        keys = list(feats)
        pred = model.predict(np.asarray(list(feats.values())), raw_score=True)
        bonus = {k: .5*(1+np.clip(s, -3, 3)/3) for k, s in zip(keys, pred) if s >= -1}
        return sorted(order, key=lambda k: -(base_score[k] + bonus.get(k, 0.)))

    ev = [r for r in best.values() if r[3] in held]
    for label, subset, cap in [('HOLDOUT', ev, 25),
                               ('NP_VT15', [r for r in ev if r[3] in split['np_examples']], 15)]:
        results, start = [], time.monotonic()
        for q in subset:
            donor = next((n for n in subset if n[5] == q[5] and n[3] != q[3]), None)
            if donor is None:
                continue
            pool = candidates(q)
            base_score = {k: v[2]-.1*v[1] for k, v in pool.items()}
            order = list(pool)[:cap]
            direct, feats = analog(q, pool, set())
            blind_q = (*q[:2], donor[2], *q[3:])
            bd, bf = analog(blind_q, pool, set())
            rankings = [order, replay(order, feats, direct), replay(order, bf, bd)]
            results.append((q[3], [1/(r.index(q[3])+1) if q[3] in r else 0. for r in rankings]))
        assert results, label
        frame = pd.DataFrame([r for _, r in results], index=[k for k, _ in results])
        v = frame.groupby(level=0).mean().to_numpy()
        delta = v[:, 1]-v[:, 0]
        ci = np.quantile(delta[RNG.integers(len(v), size=(1000,len(v)))].mean(1), [.025,.975])
        print(f'M41_ANALOG|{label}|baseline=VT0_competition_route_mass|n={len(v)}|base={v[:,0].mean():.6f}'
              f'|agree={v[:,1].mean():.6f}|blind={v[:,2].mean():.6f}|rescues={(delta>0).sum()}'
              f'|damages={(delta<0).sum()}|boot95_lo={ci[0]:.6f}|boot95_hi={ci[1]:.6f}'
              f'|ms_per_query={1000*(time.monotonic()-start)/len(results):.2f}', flush=True)


run()
