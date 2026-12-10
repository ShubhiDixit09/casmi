def _vt_frnet_rerank(R, test_path, strat, is_rerun, w_fr=0.35, kn=15, budget_s=720.0, session_end_h=8.60):
    """Hardened CPU fp32 FRNet reranker on top-kn VT candidates with strict time/session guards."""
    import gc, glob as _g, importlib.util, os, shutil, sys, tempfile, time as _t
    from pathlib import Path
    import numpy as np, pandas as pd, torch

    t_fr = _t.monotonic()
    deadline = t_fr + budget_s
    nb_t0 = globals().get('NB_T0')
    if is_rerun:
        if not isinstance(nb_t0, (int, float)):
            print('[vt-frnet] missing session clock; baseline kept', flush=True)
            return
        remaining = session_end_h * 3600 - (_t.time() - nb_t0)
        if remaining < 60:
            print('[vt-frnet] insufficient session time; baseline kept', flush=True)
            return
        deadline = min(deadline, t_fr + remaining)

    ff, nets, model_audit = _f3_load(_f3_find_assets('/kaggle/input'))
    n_models = model_audit['n_models']
    assert n_models == 2

    target_mids = set(R.keys()) if strat is None else (set(R.keys()) & set(strat))
    te_fr = pd.read_parquet(test_path, columns=[
        'molecule_id', 'ms2_mzs', 'ms2_normalized_intensities', 'adduct', 'ionization_mode', 'precursor_mz'])
    te_fr['molecule_id'] = te_fr['molecule_id'].astype(str)
    te_fr = te_fr[te_fr['molecule_id'].isin(target_mids)]
    specs_by_mid = {}
    for r in te_fr.itertuples(index=False):
        try:
            prec = float(r.precursor_mz)
            if not np.isfinite(prec):
                continue
            add = str(r.adduct)
            ion = str(getattr(r, 'ionization_mode', '') or '').lower()
            mode = 1 if ion.startswith('pos') else (-1 if ion.startswith('neg') else (1 if add.endswith('+') else -1))
            specs_by_mid.setdefault(r.molecule_id, []).append(dict(
                mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                adduct=add, mode=mode, prec=prec))
        except Exception:
            continue
    del te_fr

    n_ok = top_moved = n_err = n_stopped = 0
    with torch.no_grad():
        for mid in sorted(target_mids):
            if _t.monotonic() >= deadline:
                n_stopped = 1
                break
            d = R.get(mid)
            sp_list = specs_by_mid.get(mid)
            if not d or not sp_list:
                continue
            n = min(int(kn), len(d.get('smiles') or []))
            if n < 2:
                continue
            try:
                spec = ff.merge_spectra(sp_list)
                if spec is None or len(spec['mz']) < 3:
                    continue
                qtab = ff.query_table(spec)
                feats, pos = [], []
                for idx_c, smi in enumerate(d['smiles'][:n]):
                    if _t.monotonic() >= deadline:
                        break
                    try:
                        f = ff.featurize(spec, qtab, smi)
                        if f is not None:
                            feats.append(f); pos.append(idx_c)
                    except Exception:
                        pass
                if _t.monotonic() >= deadline:
                    n_stopped = 1
                    break
                if len(feats) < 2:
                    continue
                nn_ = np.array([f['node_cat'].shape[0] for f in feats], np.int32)
                ne = np.array([f['edge'].shape[0] for f in feats], np.int32)
                npk = np.array([f['peak_x'].shape[0] for f in feats], np.int32)
                shift = np.concatenate([[0], np.cumsum(nn_)[:-1]])
                edge = np.concatenate([f['edge'] for f in feats], 0).astype(np.int64) + np.repeat(shift, ne)[:, None]
                P = int(npk.max())
                px = np.zeros((len(feats), P, 7), np.float32)
                pm = np.zeros((len(feats), P), bool)
                rr = np.repeat(np.arange(len(feats)), npk)
                cc = np.arange(int(npk.sum())) - np.repeat(np.concatenate([[0], np.cumsum(npk[:-1])]), npk)
                px[rr, cc] = np.concatenate([f['peak_x'] for f in feats], 0)
                pm[rr, cc] = True
                def _T(a, dt=torch.float32): return torch.as_tensor(np.ascontiguousarray(a), dtype=dt)
                b = dict(node_cat=_T(np.concatenate([f['node_cat'] for f in feats]).astype(np.int64), torch.long),
                         node_x=_T(np.concatenate([f['node_x'] for f in feats]).astype(np.float32)),
                         edge=_T(edge, torch.long),
                         edge_cat=_T(np.concatenate([f['edge_cat'] for f in feats]).astype(np.int64), torch.long),
                         edge_x=_T(np.concatenate([f['edge_x'] for f in feats]).astype(np.float32)),
                         peak_x=_T(px), peak_mask=_T(pm, torch.bool),
                         glob_x=_T(np.stack([f['glob_x'] for f in feats]).astype(np.float32)),
                         graph=_T(np.repeat(np.arange(len(feats)), nn_).astype(np.int64), torch.long), n_graphs=len(feats))
                model_z = []
                for net in nets:
                    logits = net(b).float().cpu().numpy().reshape(-1)
                    scores = np.full(n, np.nan, np.float64)
                    scores[np.asarray(pos)] = logits
                    good = np.isfinite(scores)
                    z = np.full(n, np.nan, np.float64)
                    if good.sum() >= 2:
                        values = scores[good]
                        z[good] = (values - values.mean()) / (values.std() if values.std() > 1e-8 else 1.0)
                    model_z.append(z)
                model_z = np.stack(model_z)
                counts = np.isfinite(model_z).sum(axis=0)
                if np.count_nonzero(counts) < 2 or _t.monotonic() >= deadline:
                    continue
                z_fr = np.divide(np.nansum(model_z, axis=0), counts, out=np.zeros(n), where=counts > 0)
                base_sn = np.asarray(d['sn'][:n], np.float64) if len(d.get('sn') or []) >= n else np.asarray(d['s'][:n], np.float64)
                comb = base_sn + float(w_fr) * z_fr
                o = [int(i) for i in np.argsort(-comb, kind='stable')]
                first_before = d['smiles'][0]
                updated = {}
                for key in ('smiles', 'keys', 'fz', 'prior', 'pc', 's', 'nb', 'sn'):
                    values = d.get(key)
                    if values is not None and len(values) >= n:
                        updated[key] = [values[i] for i in o] + list(values[n:])
                updated['sn'] = [float(comb[i]) for i in o]
                d.update(updated)
                n_ok += 1
                top_moved += int(d['smiles'][0] != first_before)
            except Exception:
                n_err += 1
                continue

    del nets
    gc.collect()
    print(f'[vt-frnet] reranked {n_ok}/{len(target_mids)} (err={n_err}, guard_stop={n_stopped}), n_models={n_models}, '
          f'top1_moved={top_moved}, kn={kn}, w_fr={w_fr}, {_t.monotonic()-t_fr:.1f}s on cpu', flush=True)
    if not is_rerun:
        assert n_models == 2 and n_ok >= 1, 'smoke run: VT FRNet scored 0 molecules'



