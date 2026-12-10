import collections, json, math, os, time
import numpy as np
import pandas as pd
# ===== VT x ANALOG AGREEMENT (own work) =====
# The virtual NP tier (VT) scores every one-step derivative of the candidate pool by fingerprint fit + route prior.
# Our analog channel proposes derivatives of *mass-shifted spectral neighbours* and ranks them with a LightGBM ranker.
# The two signals are independent; a VT candidate that our channel also proposes gets a score bonus
#     s += AGREE_W * (1 + clip(pred, -3, 3) / 3)          (pred >= AGREE_MIN_PRED only)
# and the VT merge is redone with the VT's own rule on the list the VT was given. Only molecules on which the VT acted
# (its stratum) are touched; any failure keeps the current submission.
AGREE_ON = True
AGREE_W = 0.5
AGREE_MIN_PRED = -1.0
AGREE_DIRECT_TAU = 0.80         # molecules with a direct library match keep the current list
AGREE_VARIANTS = ()             # extra weights written as submission_agree_w<W>.csv (validation), submission.csv unchanged by them
AGREE_TOWER = False             # also give the bonus to the pipeline's own answers (tower) the analog channel proposes


def _vt_agree(work='/kaggle/working', w=None, write_to=None):
    w = AGREE_W if w is None else w
    import collections
    import json
    import sys
    t0 = time.time()
    vdir = os.path.join(work, 'vt_channel')
    if not os.path.exists(os.path.join(work, 'vt_lists.json')):     # VT skipped (e.g. fast commit): nothing to agree with
        print('[agree] no vt_lists.json: skipped', flush=True)
        return
    if vdir not in sys.path:
        sys.path.insert(0, vdir)
    import vt_core
    R = json.load(open(os.path.join(work, 'vt_lists.json')))
    A = json.load(open(os.path.join(work, 'analog_cands.json'), encoding='utf-8'))
    before = dict(pd.read_csv(os.path.join(work, 'submission_before_vt.csv'), dtype=str, keep_default_na=False).values)
    sub_path = os.path.join(work, 'submission.csv')
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    audit = collections.Counter()
    new = []
    for mid, cur in zip(sub.molecule_id, sub.smiles):
        d, a, b = R.get(str(mid)), A.get(str(mid)), before.get(str(mid))
        if d is None or a is None or b is None or a['direct'] >= AGREE_DIRECT_TAU or not d.get('smiles'):
            new.append(cur)
            continue
        try:
            L = [t for t in b.split(';') if t][:25]
            if ';'.join(vt_core.merge(L, d, VT_RULE)) != cur:     # VT did not act here (outside its stratum) or a later edit
                audit['outside'] += 1
                new.append(cur)
                continue
            def _b(k):
                p = a['cands'].get(k)
                return w * (1 + max(-3.0, min(3.0, p)) / 3) if (p is not None and p >= AGREE_MIN_PRED) else 0.0
            bonus = [_b(k) for k in d['keys']]
            tb = [_b(k) if k else 0.0 for k in (d.get('tower_keys') or [])] if AGREE_TOWER else []
            if not any(bonus) and not any(tb):
                audit['no_overlap'] += 1
                new.append(cur)
                continue
            s2 = [s + x for s, x in zip(d['s'], bonus)]
            order = sorted(range(len(s2)), key=lambda i: -s2[i])
            d2 = dict(d, smiles=[d['smiles'][i] for i in order], keys=[d['keys'][i] for i in order],
                      s=[s2[i] for i in order])
            if any(tb):                     # merge compares s with (tower_fz - mean) / sd: add the bonus in fz units
                sd = d['fz_sd'] or 1.0
                d2['tower_fz'] = [(f + x * sd) if f is not None else f for f, x in zip(d['tower_fz'], tb)]
                audit['tower_bonus'] += sum(1 for x in tb if x)
            M = vt_core.merge(L, d2, VT_RULE)
            assert 1 <= len(M) <= 25 and all(isinstance(t, str) and t and ';' not in t for t in M)
            out = ';'.join(M)
            audit['agree'] += 1
            audit['changed'] += out != cur
            audit['top1'] += M[0] != cur.split(';')[0]
            new.append(out)
        except Exception:  # noqa: BLE001 - one molecule must never sink the submission
            if not IS_RERUN:
                raise
            audit['error'] += 1
            new.append(cur)
    res = sub.assign(smiles=new)
    assert len(res) == len(sub)
    audit['seconds'] = round(time.time() - t0)
    if write_to:
        res.to_csv(os.path.join(work, write_to), index=False)
        print(f'[agree w={w}]', dict(audit), flush=True)
        return
    sub.to_csv(os.path.join(work, 'submission_before_agree.csv'), index=False)
    res.to_csv(sub_path + '.tmp', index=False)
    os.replace(sub_path + '.tmp', sub_path)
    print('[agree]', dict(audit), flush=True)


if AGREE_ON:
    try:
        for _w in AGREE_VARIANTS:
            _vt_agree(w=_w, write_to=f'submission_agree_w{_w}.csv')
        _vt_agree()
    except Exception:
        import traceback
        traceback.print_exc()
        if not IS_RERUN:
            raise
        print('[agree] failed; existing submission preserved.')
