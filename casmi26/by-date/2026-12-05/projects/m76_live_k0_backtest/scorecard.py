"""Score labeled M76 rankings. Import the pinned chemistry metric on Kaggle."""
from pathlib import Path
import time

ARMS = ('K0', 'K2', 'M1', 'N1', 'S2', 'P1', 'P2_a050', 'P2_a100')
BUCKETS = {
    'Regime_A_seen80': 60, 'Regime_B_iso_lt80': 130,
    'Regime_C_uncov_pos': 30, 'Regime_C_neg': 30,
}


def scorecard(truth, runs, canonicalize, output_dir):
    """Use exact labeled IDs and one shared paired bootstrap draw across arms."""
    import numpy as np
    import pandas as pd

    truth = truth.set_index('query_id', verify_integrity=True)
    if truth.regime.value_counts().to_dict() != BUCKETS:
        raise ValueError(f'Incorrect regime counts: {truth.regime.value_counts().to_dict()}')
    if set(runs) != set(ARMS):
        raise ValueError('Missing exact historical or candidate rankings')
    ids = list(truth.index)
    truth_keys = truth.true_smiles.map(canonicalize)
    if not truth_keys.notna().all():
        raise ValueError('Invalid canonical truth')
    rr, leaders = {}, {}
    for arm, run in runs.items():
        orders = run['rankings']
        if set(orders) != set(ids):
            raise ValueError(f'{arm}: query membership mismatch')
        keys = [list(dict.fromkeys(key for sm in orders[q][:25] if (key := canonicalize(sm)))) for q in ids]
        rr[arm] = np.asarray([1 / (row.index(key) + 1) if key in row else 0.
                              for row,key in zip(keys,truth_keys)])
        leaders[arm] = np.asarray([row[0] if row else '' for row in keys])
    rng = np.random.default_rng(76)
    draws = rng.integers(len(ids), size=(1000, len(ids)))
    masks = {bucket: truth.regime.eq(bucket).to_numpy() for bucket in BUCKETS}
    flips = []
    for arm in ARMS:
        values = rr[arm]
        delta = values - rr['K0']
        lines = [f'M76_BT|arm={arm}', f'MRR25={values.mean():.6f}',
                 f'Recall25={(values>0).mean():.6f}',
                 f'Cond_MRR25={(values[values>0].mean() if (values>0).any() else 0.):.6f}']
        for bucket, mask in masks.items():
            lines.append(f'{bucket}={values[mask].mean():.6f}')
        for anchor in ('K0','M1'):
            lo,hi = np.quantile((values-rr[anchor])[draws].mean(1),[.025,.975])
            lines += [f'lo_vs_{anchor}={lo:.6f}',f'hi_vs_{anchor}={hi:.6f}']
        moved = leaders[arm] != leaders['K0']
        for regime in 'ABC':
            mask = truth.regime.str.startswith('Regime_'+regime+'_').to_numpy()
            lines.append(f'top1_flip_pct_{regime}={100*moved[mask].mean():.4f}')
        secs = float(runs[arm]['seconds'])
        lines += [f'rescues={(delta>0).sum()}', f'damages={(delta<0).sum()}',
                  f'fallback_count={int(runs[arm]["fallback_count"])}',
                  f'ms_per_query={secs*1000/len(ids):.3f}',
                  f'projected_arm_s_N3000={secs*3000/len(ids):.2f}']
        print('|'.join(lines),flush=True)
        if arm in ('P1','P2_a050','P2_a100'):
            for i in np.flatnonzero(moved):
                flips.append((arm, ids[i], truth.regime.iloc[i], leaders['K0'][i], leaders[arm][i], delta[i]))
    dest = Path(output_dir)
    dest.mkdir(parents=True,exist_ok=True)
    flip_frame = pd.DataFrame(flips,columns=['arm','query_id','regime','k0_top1','new_top1','delta_rr'])
    flip_frame.assign(magnitude=flip_frame.delta_rr.abs()).sort_values('magnitude',ascending=False,
        kind='stable').drop(columns='magnitude').head(20).to_csv(dest/'rank1_flips.csv',index=False)
    mrr = {arm: vals.mean() for arm,vals in rr.items()}
    passed = mrr['S2'] < mrr['N1'] and mrr['P1'] < mrr['K0'] <= mrr['M1']
    print('M76_CALIBRATION_PASS' if passed else 'M76_CALIBRATION_FAIL',flush=True)
    return passed
