import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

FEATURES_REQUIRED = {'query_id','smiles','key','truth','base_rank','base_neural',
                     'blind_base_neural','v3','blind_v3','is_np_vt15','upstream_oof',
                     'vt_pid_cos','vt_pid_matches','blind_vt_pid_cos','blind_vt_pid_matches',
                     'fragment_sign','neutral_mass','precursor_mz','mz','intensity',
                     'blind_mz','blind_intensity','blind_donor_mass','direct_lib_sim',
                     'blind_direct_lib_sim','has_negative_spectrum','ice_cos','glacier_cos',
                     'blind_ice_cos','blind_glacier_cos','fiora_cos','blind_fiora_cos'}
ARMS = ('0 Fold0+VT PID','1 K2 FIORA neg','2 NLC','3 Clean formula','4 Analog agreement',
        '4b Analog insertion','5 H1N1 locked','5b H1N1 unlocked',
        '6 FACS neural','6b SDR','7 Job 3B ensemble')
PREVIOUS = dict(zip(ARMS[1:],(ARMS[0],ARMS[1],ARMS[2],ARMS[3],ARMS[3],ARMS[4],
                             ARMS[4],ARMS[6],ARMS[6],ARMS[8])))

def validate(path, fixture=False):
    parquet = pq.ParquetFile(path)
    names = set(parquet.schema_arrow.names)
    missing = FEATURES_REQUIRED-names
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    f = parquet.read().to_pandas()
    if f.duplicated(['query_id','key']).any() or not f.upstream_oof.eq(True).all():
        raise ValueError('Duplicate metric keys or missing OOF flags')
    if f.groupby('query_id').truth.nunique().ne(1).any():
        raise ValueError('Truth keys disagree within queries')
    if fixture:
        if len(f)!=35 or f.query_id.nunique()!=3:
            raise ValueError('Expected the verified 35-row / 3-query smoke export')
        return f
    if set(f.query_id)!=set(COHORT_KEYS) or set(f.loc[f.is_np_vt15,'query_id'])!=set(NP_KEYS):
        raise ValueError('Job 3A export does not cover the exact 338 / 238 cohort identities')
    return f

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def require_one(root, pattern):
    hits = sorted(root.rglob(pattern))
    if len(hits)!=1:
        raise FileNotFoundError(f'{pattern}: expected one match, found {hits}')
    return hits[0]

def main():
    root = Path(os.environ.get('UNIFIED_CV_INPUT','/kaggle/input'))
    candidates = require_one(root,'m47_candidates.parquet')
    frame = validate(candidates)
    receipt = json.loads(require_one(root,'unified_cv_receipt.json').read_text())
    if receipt['candidates_sha256']!=digest(candidates):
        raise ValueError('Candidate Parquet hash mismatch')
    for name in ('fold0','simnp_v3','parent_library','blind_donors'):
        if not receipt['source_keys'][name] or set(receipt['source_keys'][name])&set(HOLDOUT):
            raise ValueError(f'Canonical holdout exclusion not verified for {name}')
    # Exact production VT/physics decisions require an ordered stage trace. A neural score table
    # cannot recover candidates removed upstream or reconstruct protected forward pairs.
    traces = require_one(root,'unified_stage_orders.json')
    if receipt['stage_orders_sha256']!=digest(traces):
        raise ValueError('Stage order trace hash mismatch')
    iso = set(receipt['iso174_keys'])
    if len(iso)!=174:
        raise ValueError('Expected the exact Iso174 identity manifest')
    raw = json.loads(traces.read_text())
    for q,g in frame.groupby('query_id',sort=False):
        if q not in raw or raw[q]['truth']!=g.truth.iloc[0]:
            raise ValueError(f'Parquet and trace disagree on truth for {q}')
    eval_groups = {'ALL_UNSEEN':sorted(COHORT_KEYS),'NP_VT15':sorted(NP_KEYS),'Iso174':sorted(iso)}
    if any(q not in raw for cohort in eval_groups.values() for q in cohort):
        raise ValueError('Stage order traces must cover all fixed cohort identities')
    replay_local_stages(frame,raw,receipt['arms'],root)
    table = evaluate(raw,eval_groups,receipt['arms'])
    path = Path('/kaggle/working/unified_cv_ledger.md')
    path.write_text(table,encoding='utf-8')
    print(table)

def evaluate(rows, cohorts, arm_provenance):
    def rr(order, truth):
        return 1./(order.index(truth)+1) if truth in order[:25] else 0.
    def ci(delta,rng):
        ix=rng.integers(len(delta),size=(1000,len(delta)))
        lo,hi=np.quantile(delta[ix].mean(1),[.025,.975])
        return float(lo),float(hi)
    def rank_map(arm,q):
        row=rows[q]
        view=row['orders'].get(arm)
        if view is None:
            raise ValueError(f'Missing {arm} candidate replay for {q}')
        for order in (view['real'],view.get('blind')):
            if order is not None and len(order)!=len(set(order)):
                raise ValueError(f'Duplicate candidate keys in {arm} for {q}')
        prev=PREVIOUS.get(arm)
        if arm in (ARMS[2],ARMS[6],ARMS[8],ARMS[9]):
            incoming=row['orders'][prev]
            for mode in ('real','blind'):
                a,b=incoming.get(mode),view.get(mode)
                if (a is None)!=(b is None):
                    raise ValueError(f'Paired real/blind stage coverage changed for {q}')
                if a is not None and (a[:1]!=b[:1] or set(a)!=set(b)):
                    raise ValueError(f'Rank-lock or membership violation in {arm} for {q}')
        return rr(view['real'],row['truth']),np.nan if view.get('blind') is None else rr(view['blind'],row['truth'])
    header=['| Sub | Sub ID | Exact Diff | Unified OOF CV 338 / NP_VT15 / Iso174 | Paired 95% CI vs Arm 0 / prior | Blind Delta | Public LB | Status |',
            '|---|---|---|---|---|---|---|---|']
    rng=np.random.default_rng(58)
    for arm in ARMS:
        if not arm_provenance.get(arm):
            header.append(f'| {arm} | — | Required stage receipt absent | — | — | — | — | CV PENDING |')
            continue
        measured=[]; cis=[]; blind=[]; verdicts=[]
        for name,keys in cohorts.items():
            if not keys:
                raise ValueError(f'Empty cohort {name}')
            base=np.array([rank_map(ARMS[0],q) for q in keys])
            prior=np.array([rank_map(PREVIOUS.get(arm,ARMS[0]),q) for q in keys])
            val=np.array([rank_map(arm,q) for q in keys])
            delta=val[:,0]-prior[:,0]
            p=ci(delta,rng)
            b=ci(val[:,0]-base[:,0],rng)
            mask=np.isfinite(val[:,1]) & np.isfinite(prior[:,1]) & np.isfinite(base[:,1])
            if not mask.any():
                raise ValueError(f'No matched blind results for {name} / {arm}')
            bd=val[mask,0].mean()-val[mask,1].mean()
            paired_blind_lift=(val[mask,1]-prior[mask,1]).mean()
            paired_real_lift=delta[mask].mean()
            verdicts.append(p[0]>0 and b[0]>0 and paired_real_lift>paired_blind_lift)
            measured.append(f'{name} {val[:,0].mean():.6f} ({len(keys)}), resc/dmg {(delta>0).sum()}/{(delta<0).sum()}')
            cis.append(f'{name} [{b[0]:+.6f},{b[1]:+.6f}] / [{p[0]:+.6f},{p[1]:+.6f}]')
            blind.append(f'{name} {bd:+.6f} ({mask.sum()})')
        verdict='REFERENCE' if arm==ARMS[0] else 'PASS' if all(verdicts) else 'FAIL'
        header.append(f'| {arm} | — | {arm_provenance[arm]} | {"; ".join(measured)} | {"; ".join(cis)} | {"; ".join(blind)} | — | {verdict} |')
    return '\n'.join(header)+'\n'
