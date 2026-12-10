# ===== Ours (STRAT): the late stages by molecule group =====
# The formula-consensus overlay, the analog rank-2 insert and the ICE+GL isomer fusion were judged on the whole board.
# They can only help a list whose answer sits at ranks 2-4 and can only hurt one whose answer is already first, and the
# two groups differ in that balance: outside the weak group the answer is in the top two for almost every list, inside it
# the answer is first or (mostly) absent. This cell gives ONE group its list from an earlier snapshot (so those stages are
# undone there) and leaves the other group's final list alone. Runs last; any error keeps submission.csv.
STRAT_ON = True
STRAT_GROUP = 'weak'          # 'weak' | 'nonweak': the group that gets the snapshot list
STRAT_SNAPSHOT = 'submission_pre_overlay.csv'    # snapshot file in /kaggle/working


def _strat(work='/kaggle/working'):
    import json, os, time
    import pandas as pd
    t0 = time.time()
    sub_path = os.path.join(work, 'submission.csv')
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    sp = os.path.join(work, STRAT_SNAPSHOT)
    if not os.path.exists(sp):
        print(f'[strat] snapshot {STRAT_SNAPSHOT} not found: submission.csv kept', flush=True)
        assert globals().get('IS_RERUN') or STRAT_SNAPSHOT == 'submission_pre_an2.csv', 'snapshot missing in the commit run'
        return
    snap = dict(pd.read_csv(sp, dtype=str, keep_default_na=False).iloc[:, :2].values)
    weak = _weak_group(work)
    ids = [str(m) for m in sub.molecule_id]
    pick = set(m for m in ids if (m in weak) == (STRAT_GROUP == 'weak'))
    new, changed, r1, missing = [], 0, 0, 0
    for m, x in zip(ids, sub.smiles):
        y = x
        if m in pick:
            s = snap.get(m)
            lst = [t for t in (s or '').split(';') if t][:25]
            if lst:
                y = ';'.join(lst)
            else:
                missing += 1
        new.append(y); changed += y != x; r1 += y.split(';')[0] != x.split(';')[0]
    res = sub.assign(smiles=new)
    assert len(res) == len(sub) and (res.molecule_id == sub.molecule_id).all()
    assert all(1 <= len(v.split(';')) <= 25 and all(v.split(';')) for v in res.smiles)
    sub.to_csv(os.path.join(work, 'submission_pre_strat.csv'), index=False)
    res.to_csv(sub_path + '.strat_tmp', index=False); os.replace(sub_path + '.strat_tmp', sub_path)
    print('[strat] applied:', json.dumps(dict(group=STRAT_GROUP, snapshot=STRAT_SNAPSHOT, molecules=len(sub), weak=len(weak), picked=len(pick),
                                               changed=changed, rank1_changed=r1, missing=missing, seconds=round(time.time() - t0, 1))), flush=True)


if STRAT_ON:
    try:
        _strat()
    except Exception:
        import traceback
        traceback.print_exc()
        if not globals().get('IS_RERUN'):
            raise
        print('[strat] failed in the scoring rerun: submission.csv kept', flush=True)
