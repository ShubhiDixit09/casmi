import collections, json, math, os, time
import numpy as np
import pandas as pd
# ===== ANALOG CHANNEL (own work): generated analogs of mass-shifted spectral neighbours =====
# Class-3 test molecules are not in PubChem, so no retrieved candidate can be right. For each molecule we find
# library spectra whose precursor differs by a known biotransformation (hydroxylation, methylation, glycosylation,
# acylation, ...) and that match under modified cosine, apply that edit to the neighbour at every valid site, rank
# the analogs with a LightGBM ranker (trained on held-out library molecules) and insert the best ones.
ANALOG_ON = True
ANALOG_DIRECT_TAU = 0.80        # molecules with a direct library match (class 1) keep the pipeline list
ANALOG_SLOTS = (2, 4, 6)        # 1-based ranks given to the top analogs
ANALOG_MIN_PRED = -1e9          # ranker-score floor for inserting the top analog
ANALOG_MAX_HOURS = 6.5
ANALOG_TOP1_PRED = None         # ranker score above which the top analog takes rank 1 (None: never)
ANALOG_MODEL = 'analog_ranker3.txt'
ANALOG_FPNET = True
ANALOG_MODE = 'dump'
ANALOG_DUMP_K = 200             # dump: candidates kept per molecule
ANALOG_RERANK_W = 2.0           # rerank: score = -log(rank) + W * (1 + clip(pred, -3, 3) / 3) for list members that are analogs
ANALOG_INSERT_PRED = -1e9       # insert: ranker-score floor for inserting analogs that are not in the list
ANALOG_KEEP_LEADER = False      # rerank: never move the pipeline's rank 1
ANALOG_LOOP_CAP_S = 2700        # ours: wall cap on the per-molecule loop (commit: 284 s for 400 molecules)
ANALOG_END_HOURS = 7.25         # ours: no molecule starts after this session time


def _analog_logits(dst, work):
    """FPNet A+B and fold0 logits per test molecule, computed in a subprocess (its casmi package stays isolated)."""
    import glob
    import subprocess
    import sys
    find = lambda pat: sorted(glob.glob('/kaggle/input/**/' + pat, recursive=True))
    code = os.path.dirname(os.path.dirname(find('casmi26-v3-models/code/casmi/fpnet.py')[0]))
    ab = find('casmi26-v3-models/fpnet_*.pt')
    fold0 = find('fpnet_fold0.pt')[0]
    bits = np.load(find('casmi26-v2-pool/fp_bits.npy')[0])
    assert len(ab) == 2, ab
    out = {}
    jobs = [(str(COMP / 'test.parquet'), os.path.join(work, 'analog_logits.npz'))]
    if not IS_RERUN:   # commit run: check the logits against the panel's published ones
        tr = pd.read_parquet(COMP / 'train.parquet', filters=[('ingest_lib', '==', 'enveda-np-examples')])
        tr['molecule_id'] = tr.inchikey14
        tr.to_parquet(os.path.join(work, 'analog_np.parquet'))
        jobs.append((os.path.join(work, 'analog_np.parquet'), os.path.join(work, 'analog_np_logits.npz')))
    for src, dst_npz in jobs:
        r = subprocess.run([sys.executable, os.path.join(dst, 'analog_fpnet.py'), src, dst_npz, code, fold0, *ab],
                           capture_output=True, text=True, timeout=900)
        print('[analog]', (r.stdout + r.stderr).strip().splitlines()[-1:] if (r.stdout + r.stderr).strip() else r.returncode)
    z = np.load(jobs[0][1])
    out = {k: (a.astype(np.float32), b.astype(np.float32)) for k, a, b in zip(z['keys'], z['ab'], z['f0'])}
    if len(jobs) > 1:
        try:
            pl = find('panel_logits.npz')[0]
            p = np.load(pl)
            mine = np.load(jobs[1][1])
            idx = {k: i for i, k in enumerate(mine['keys'])}
            cs = [(np.corrcoef(p['ab'][i], mine['ab'][idx[k]])[0, 1], np.corrcoef(p['fold0'][i], mine['f0'][idx[k]])[0, 1])
                  for i, k in enumerate(p['keys']) if k in idx]
            print('[analog] panel logit check: n=%d corr ab=%.4f f0=%.4f scale ab=%.3f' % (
                len(cs), np.median([c[0] for c in cs]), np.median([c[1] for c in cs]),
                float(np.median([np.std(mine['ab'][idx[k]]) / np.std(p['ab'][i]) for i, k in enumerate(p['keys']) if k in idx]))))
        except Exception as exc:  # noqa: BLE001
            print('[analog] panel check failed', repr(exc))
    return out, bits


def _analog_overlay(work='/kaggle/working'):
    import glob
    import shutil
    import sys
    t0 = time.time()
    if (t0 - NB_T0) / 3600 > ANALOG_MAX_HOURS:
        print('[analog] skipped: session time guard')
        return
    src = str(_v66ag_input / 'analog_core.py')
    assert src, 'analog dataset not attached'
    dst = os.path.join(work, 'analog_src')
    shutil.copytree(os.path.dirname(src), dst, dirs_exist_ok=True)   # numba caches need a writable dir
    sys.path.insert(0, dst)
    import analog_core as ac
    import lightgbm as lgb

    sub_path = os.path.join(work, 'submission.csv')
    sub = pd.read_csv(sub_path if os.path.isfile(sub_path) else COMP / 'sample_submission.csv', dtype=str,
                      keep_default_na=False)
    test = pd.read_parquet(COMP / 'test.parquet')
    lib = ac.library_from_parquet(str(COMP / 'train.parquet'))
    print(f'[analog] library {len(lib.prec):,} spectra / {len(lib.structs):,} structures in {time.time() - t0:.0f}s')
    model = lgb.Booster(model_file=os.path.join(dst, ANALOG_MODEL))
    feats = model.feature_name()
    logits, bits = {}, None
    if ANALOG_FPNET:
        try:
            logits, bits = _analog_logits(dst, work)
        except Exception as exc:  # noqa: BLE001 - analogs still rank without the fingerprint features
            print('[analog] fpnet logits unavailable:', repr(exc))
    test = test.sort_values('base_peak_intensity', ascending=False)
    qspecs = {}
    for r in test.itertuples(index=False):
        m, i = ac.top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
        if len(m) >= 3:
            qspecs.setdefault(r.molecule_id, []).append((r.adduct, float(r.precursor_mz), m, i))
    audit = collections.Counter()
    rows, new = [], []
    cache = {}
    dumped = {}
    _an_deadline = min(time.time() + ANALOG_LOOP_CAP_S, NB_T0 + ANALOG_END_HOURS * 3600)   # ours
    for mid, smis in zip(sub.molecule_id, sub.smiles):
        if time.time() > _an_deadline:   # ours: partial dump is still written below
            audit['deadline'] += 1
            new.append(smis)
            continue
        lst = [s for s in smis.split(';') if s]
        try:
            q = qspecs.get(mid, [])
            dm, _ = ac.direct_match(lib, q)
            nb = ac.neighbours(lib, q)
            cands = ac.generate_candidates(lib, nb) if nb else None
            if cands is None or cands.empty:
                audit['no_cands'] += 1
                new.append(smis)
                continue
            f = ac.features(cands, q, frag_cache=cache)
            z = logits.get(mid)
            f = ac.add_fp_features(f, z[0] if z else None, z[1] if z else None, bits)
            f['pred'] = model.predict(f[feats])
            f = f.sort_values('pred', ascending=False)
            rows.append(dict(molecule_id=mid, direct=dm, n_nb=len(nb), n_cands=len(f), top_pred=f.pred.iloc[0],
                             top_smiles=f.smiles.iloc[0], top_sc=f.max_sc.iloc[0]))
            if ANALOG_MODE == 'dump':             # record candidates only (read later by the VT agreement cell)
                top = f.drop_duplicates('ik14').head(ANALOG_DUMP_K)
                dumped[mid] = dict(direct=float(dm), cands={k: float(p) for k, p in zip(top.ik14, top.pred)},
                                   smiles={k: s for k, s in zip(top.ik14.head(5), top.smiles.head(5))})   # ours (N34-A): for the AN2 cell
                new.append(smis)
                continue
            if dm >= ANALOG_DIRECT_TAU or f.pred.iloc[0] < ANALOG_MIN_PRED:
                audit['gated'] += 1
                new.append(smis)
                continue
            keys = [ac.ik14(s) for s in lst]
            out = list(lst)
            if ANALOG_MODE in ('rerank', 'both'):
                amap = dict(zip(f.ik14, f.pred))
                sc = [-math.log(i + 1) + (ANALOG_RERANK_W * (1 + max(-3.0, min(3.0, amap[k])) / 3) if k in amap else 0.0)
                      for i, k in enumerate(keys)]
                if ANALOG_KEEP_LEADER:
                    sc[0] = float('inf')
                order = sorted(range(len(out)), key=lambda i: -sc[i])
                audit['reranked'] += int(order[0] != 0)
                out, keys = [out[i] for i in order], [keys[i] for i in order]
            if ANALOG_MODE == 'rerank':
                new.append(';'.join(out[:25]))
                audit['changed'] += 1
                continue
            f = f[~f.ik14.isin(keys) & (f.pred >= ANALOG_INSERT_PRED)] if ANALOG_MODE == 'both' else f
            if f.empty:
                new.append(';'.join(out[:25]))
                continue
            slots = ANALOG_SLOTS
            if ANALOG_TOP1_PRED is not None and f.pred.iloc[0] >= ANALOG_TOP1_PRED:
                slots = (1,) + tuple(ANALOG_SLOTS[1:])
                audit['top1'] += 1
            for slot, (k, s) in zip(slots, zip(f.ik14, f.smiles)):
                if k in keys[:slot]:
                    continue                      # already at or above this slot
                if k in keys:
                    j = keys.index(k)
                    out.pop(j)
                    keys.pop(j)
                    audit['moved'] += 1
                else:
                    audit['inserted'] += 1
                out.insert(slot - 1, s)
                keys.insert(slot - 1, k)
            new.append(';'.join(out[:25]))
            audit['changed'] += 1
        except Exception as exc:  # noqa: BLE001 - one molecule must never sink the submission
            audit['error'] += 1
            new.append(smis)
        if len(cache) > 20000:
            cache.clear()
    res = sub.copy()
    res['smiles'] = new
    assert len(res) == len(sub) and res.smiles.str.split(';').map(len).max() <= 25
    pd.DataFrame(rows).to_csv(os.path.join(work, 'analog_audit.csv'), index=False)
    if ANALOG_MODE == 'dump':
        json.dump(dumped, open(os.path.join(work, 'analog_cands.json'), 'w', encoding='utf-8'))
        print(f'[analog] dumped candidates for {len(dumped)} molecules in {time.time() - t0:.0f}s', dict(audit))
        return
    res.to_csv(os.path.join(work, 'submission.tmp.csv'), index=False)
    os.replace(os.path.join(work, 'submission.tmp.csv'), sub_path)
    audit['seconds'] = round(time.time() - t0)
    json.dump(dict(audit), open(os.path.join(work, 'analog_audit.json'), 'w'), indent=1)
    print('[analog]', dict(audit))


if ANALOG_ON:
    try:
        _analog_overlay()
    except Exception:
        import traceback
        traceback.print_exc()
        print('[analog] overlay failed; existing submission preserved.')


# ===== ENGINE-SUPPORT RULE (own): a final leader no engine ranked first yields to the main engine's leader =====
SUPPORT_ON = False
SUPPORT_LIB_TAU = 0.75          # molecules with a strong library match are left alone


def _support_rule(work='/kaggle/working'):
    sub_path = os.path.join(work, 'submission.csv')
    ev_path = os.path.join(work, 'frozen_candidate_evidence.parquet')
    if not (os.path.isfile(sub_path) and os.path.isfile(ev_path)):
        print('[support] inputs missing; skipped')
        return
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    ev = pd.read_parquet(ev_path)
    by_mol = {m: g for m, g in ev.groupby('molecule_id', sort=False)}
    from rdkit import Chem
    from rdkit import RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    te = rdMolStandardize.TautomerEnumerator()

    def key(s):
        try:
            m = Chem.MolFromSmiles(s)
            return Chem.MolToInchiKey(te.Canonicalize(m))[:14] if m is not None else None
        except Exception:  # noqa: BLE001
            return None

    audit = collections.Counter()
    new = []
    for mid, smis in zip(sub.molecule_id, sub.smiles):
        lst = [s for s in smis.split(';') if s]
        g = by_mol.get(mid)
        if g is None or not lst or float(g.library_max.iloc[0]) >= SUPPORT_LIB_TAU:
            new.append(smis)
            continue
        ks = [key(s) for s in lst]
        ev_k = g.set_index('metric_key')
        lead = ev_k.loc[[ks[0]]] if ks[0] in ev_k.index else None
        supported = lead is not None and bool(((lead.main_rank == 1) | (lead.engine2_rank == 1) | (lead.pubchem_rank == 1)).any())
        if lead is None or supported:
            audit['kept'] += 1
            new.append(smis)
            continue
        main_top = g[g.main_rank == 1].metric_key.tolist()
        if not main_top or main_top[0] not in ks:
            audit['no_main_top_in_list'] += 1
            new.append(smis)
            continue
        j = ks.index(main_top[0])
        out = [lst[j]] + [s for i, s in enumerate(lst) if i != j]
        audit['promoted'] += 1
        new.append(';'.join(out))
    res = sub.copy()
    res['smiles'] = new
    shutil.copy(sub_path, os.path.join(work, 'submission_pre_support.csv'))
    res.to_csv(os.path.join(work, 'submission.tmp.csv'), index=False)
    os.replace(os.path.join(work, 'submission.tmp.csv'), sub_path)
    print('[support]', dict(audit))


if SUPPORT_ON:
    try:
        _support_rule()
    except Exception:
        import traceback
        traceback.print_exc()
        print('[support] failed; submission preserved.')
