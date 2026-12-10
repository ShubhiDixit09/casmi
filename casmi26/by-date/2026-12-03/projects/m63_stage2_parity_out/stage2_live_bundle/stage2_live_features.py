from functools import lru_cache
import numpy as np
import pandas as pd

SOURCE = ['vt_pid_cos','vt_pid_matches']
NEURAL = ('base_neural','v3')
PHYSICS = ('ice','glacier','fiora')
RAW = ['direct_lib_sim','in_main','in_vt','in_analog','base_rank',
       'vt_pid_cos','vt_pid_matches','np_likeness']
RAW += list(NEURAL)+[f'{k}_{field}' for k in PHYSICS for field in ('cos','match')]
FEATURES = SOURCE + [f'{k}_{f}' for k in NEURAL for f in ('raw','z','margin','formula_z')]
FEATURES += [f'{k}_{f}' for k in PHYSICS for f in ('cos','match','z','formula_rank','formula_z')]
FEATURES += ['abs_ppm','fragment_explained','loss_feasible']
MASS = np.array([12.,1.007825032,14.003074004,15.994914620,30.973761998,
                 31.972071174,18.998403163,34.968852683,78.9183376,126.904468])
ELEMENTS = ('C','H','N','O','P','S','F','Cl','Br','I')
DBE_COEFF = np.array([2,-1,1,0,1,0,-1,-1,-1,-1])


@lru_cache(maxsize=128)
def possible_masses(formula):
    counts = np.asarray(formula)
    states = int(np.prod(counts.astype(object)+1))
    # Missing feature for extreme formula sizes rather than approximate mass matching.
    if states > 2_000_000:
        return None
    ranges = np.indices(tuple(counts+1),dtype=np.int16).reshape(10,-1).T
    dbe2 = ranges @ DBE_COEFF
    if counts.size!=10:
        raise ValueError(f'path=formula got={counts.size} expected=10 elements')
    ok = (dbe2>=-3) & ((counts @ DBE_COEFF)-dbe2>=-3) & ranges.any(1)
    return np.sort(ranges[ok] @ MASS)


def matched(axis, targets):
    if not len(axis):
        return np.zeros(len(targets),dtype=bool)
    ix = np.searchsorted(axis,targets)
    left = np.clip(ix-1,0,len(axis)-1)
    right = np.clip(ix,0,len(axis)-1)
    return np.minimum(abs(axis[left]-targets),abs(axis[right]-targets))<=abs(targets)*15e-6


def explain(formula, precursor, sign, mz, intensity):
    mz,intensity = np.asarray(mz,float),np.asarray(intensity,float)
    valid = np.isfinite(mz)&np.isfinite(intensity)&(intensity>0)&(mz>0)&(mz<precursor)
    order = np.flatnonzero(valid)
    order = order[np.argsort(-intensity[order],kind='stable')[:20]]
    axis = possible_masses(formula) if formula else None
    if axis is None or not len(order):
        return np.nan,np.nan
    m,i = mz[order],intensity[order]
    explain_peaks = matched(axis,m-sign*1.0072764666)
    explain_losses = matched(axis,precursor-m[:10])
    return float(i[explain_peaks].sum()/i.sum()),float(explain_losses.mean())


def transform(frame, blind=False):
    out = frame.copy()
    prefix = 'blind_' if blind else ''
    if blind:
        for key in ('vt_pid_cos','vt_pid_matches'):
            out[key] = frame[prefix+key]
    def z(s):
        return (s-s.mean())/max(float(s.std(ddof=0)),1e-6)
    for key in NEURAL:
        raw = prefix+key
        out[key+'_raw'] = out[raw]
        out[key+'_z'] = out.groupby('query_id')[raw].transform(z)
        out[key+'_margin'] = out[raw]-out.groupby('query_id')[raw].transform('max')
        out[key+'_formula_z'] = out.groupby(['query_id','formula'],dropna=False)[raw].transform(z)
    for key in PHYSICS:
        raw = prefix+key+'_cos'
        out[key+'_z'] = out.groupby('query_id')[raw].transform(z)
        grp = out.groupby(['query_id','formula'],dropna=False)[raw]
        out[key+'_formula_z'] = grp.transform(z)
        out[key+'_formula_rank'] = grp.rank(ascending=False,method='average')
        out[key+'_cos'] = out[raw]
        out[key+'_match'] = out[prefix+key+'_match']
    out['abs_ppm'] = abs(out.exact_mass-out.neutral_mass)/out.neutral_mass*1e6
    exp = [explain(f,p,sign,m,i) for f,p,sign,m,i in zip(
        out.formula,out.precursor_mz,out.fragment_sign,out[prefix+'mz'],out[prefix+'intensity'])]
    out['fragment_explained'],out['loss_feasible'] = zip(*exp)
    return out[FEATURES].replace([np.inf,-np.inf],np.nan)
