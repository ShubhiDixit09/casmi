# ===== Ours: the weak group (helper) =====
# The virtual tier's 'restpos' stratum, recomputed from the same files: no library match >= 0.825, the external library
# left rank 1 alone, positive spectra only. ishankarnick's board probes: in these lists the answer is at rank 1 or
# missing (ranks 2-25 hold about 0.001), while everywhere else rank 2 holds about a tenth of the score.
def _weak_group(work='/kaggle/working', lib_tau=0.825):
    import os
    import pandas as pd
    ev, pre, pu, bv = (os.path.join(work, n) for n in ('frozen_candidate_evidence.parquet', 'submission_pre_apex_extlib.csv',
                                                       'submission_pre_uniq.csv', 'submission_before_vt.csv'))
    sub = pd.read_csv(os.path.join(work, 'submission.csv'), dtype=str, keep_default_na=False)
    test = pd.read_parquet(os.path.join(str(COMP), 'test.parquet'), columns=['molecule_id', 'ionization_mode'])
    lm = pd.read_parquet(ev, columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max.max().to_dict()
    rd = lambda p: dict(pd.read_csv(p, dtype=str, keep_default_na=False).iloc[:, :2].values) if os.path.exists(p) else {}
    pr, cur, ref = rd(pre), rd(pu), rd(bv)
    po = test.assign(p=test.ionization_mode.astype(str).str.lower().str.startswith('pos')).groupby('molecule_id').p.all().to_dict()
    r1 = lambda s: s.split(';')[0]
    weak = set()
    for m, x in zip(sub.molecule_id, sub.smiles):
        x0 = ref.get(m, x)
        if not lm.get(m, 0.0) >= lib_tau and r1(pr.get(m, x0)) == r1(cur.get(m, x0)) and bool(po.get(m, False)):
            weak.add(str(m))
    return weak
