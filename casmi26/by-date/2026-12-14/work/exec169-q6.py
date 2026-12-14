# ==============================================================================
# Cell 35: e143_specfc_5p_v10_h1n1 — Virtual-Aware Spectral-FC (V10+V9+CP)
#          + 5-Paradigm H1N1 Forward MS/MS Isomer Fusion (Strict sum_lam=1.00)
# ==============================================================================
import glob as _ig_glob, importlib.util as _ig_ilu, json as _ig_json, math as _ig_math
import os as _ig_os, re as _ig_re, shutil as _ig_shutil, sys as _ig_sys, time as _ig_time
from collections import Counter as _ig_Counter, defaultdict as _ig_dd
from functools import lru_cache as _ig_lru
from pathlib import Path as _ig_Path
from tempfile import TemporaryDirectory as _ig_TD
import numpy as _ig_np, pandas as _ig_pd, torch as _ig_torch
from rdkit import Chem as _ig_Chem, RDLogger as _ig_RDLogger
from rdkit.Chem import rdMolDescriptors as _ig_rdmd
_ig_RDLogger.DisableLog("rdApp.*")

_TAG = 'subq3_msagg_sparse_allpol'
ENABLE_UNANIMOUS_SWAP = True
SWAP_TAU = 0.30
SPEC_FORM_RULE = None
MSAGG_WEIGHTS = (1.4194089951139746, 1.3845015476919549, 1.0781130700020551, 0.0, 0.2780866460267366, 0.4932556094739015, 0.3662709168436014)
MSAGG_NEG_WEIGHTS = (1.4194089951139746, 1.3845015476919549, 1.0781130700020551, 0.0, 0.2780866460267366, 0.4932556094739015, 0.3662709168436014)
MSAGG_SHIELD = 0.8
MSAGG_ALPHA = 2.0
MSAGG_FORM_W = 0.3
SWAP_SIM_SHIELD = 0.70
_W_SPEC_FC = 0.35
_FC_SCALE = 1.35
_LIB_GUARD = 0.825
_FORCE_LOCK_R1 = False
_FW_PROTON, _FW_NH4, _FW_H2O, _FW_CUT = 1.007276, 18.033823, 18.010565, 1.5
_FC_MASSES = dict(C=12., H=1.00782503223, N=14.00307400443, O=15.99491461957,
                  S=31.9720711744, P=30.97376199842, F=18.99840316273,
                  Cl=34.968852682, Br=78.9183376, I=126.9044719, Si=27.976926535)


def _fw_keep_below(sp, cut):
    keep = [(float(m), float(i)) for m, i in zip(sp.get('mz') or [], sp.get('it') or []) if float(m) < cut]
    if not keep or not any(i > 0 for _, i in keep):
        return None
    return [m for m, _ in keep], [i for _, i in keep]


def _fw_proxy(sp):
    if not isinstance(sp, dict) or sp.get('mode') != 'positive':
        return None
    try:
        prec = float(sp['prec'])
    except Exception:
        return None
    if not _ig_math.isfinite(prec):
        return None
    ad = sp.get('adduct')
    if ad == '[M+NH4]+':
        M = prec - _FW_NH4
        cut = M + _FW_PROTON - _FW_CUT
    elif ad == '[M-H2O+H]+':
        M = prec + _FW_H2O - _FW_PROTON
        cut = prec - _FW_CUT
    else:
        return None
    k = _fw_keep_below(sp, cut)
    if k is None:
        return None
    out = dict(sp)
    out.update(mz=k[0], it=k[1], prec=M + _FW_PROTON, adduct='[M+H]+', mode='positive')
    return out


def _fw_gl_items_h1n1(items_cov, items_all):
    out, st = [], dict(h_only=0, na_dropped=0, proxy_mols=0, proxy_spectra=0)
    for ic, ia in zip(items_cov, items_all):
        assert ic['mid'] == ia['mid'], 'item order'
        sp = list(ic['spectra'])
        real_h = [s for s in ia['spectra'] if s.get('mode') == 'positive' and s.get('adduct') == '[M+H]+']
        prox = [p for p in (_fw_proxy(s) for s in ia['spectra']) if p is not None]
        if real_h:
            st['na_dropped'] += len(sp) - len(real_h)
            st['h_only'] += int(len(sp) != len(real_h))
            sp = real_h
        else:
            sp = prox
            if prox:
                st['proxy_mols'] += 1
                st['proxy_spectra'] += len(prox)
        out.append(dict(ic, spectra=sp))
    return out, st


def _e143_selftest():
    nh4 = dict(mz=[100.0, 250.0, 281.0, 281.6, 300.0], it=[0.2, 1.0, 0.5, 0.4, 0.9], prec=300.0, adduct='[M+NH4]+', mode='positive')
    p = _fw_proxy(nh4)
    assert p and p['adduct'] == '[M+H]+' and abs(p['prec'] - (300.0 - _FW_NH4 + _FW_PROTON)) < 1e-9
    assert p['mz'] == [100.0, 250.0, 281.0]
    wl = dict(mz=[90.0, 180.0, 199.0], it=[1.0, 0.5, 0.3], prec=200.0, adduct='[M-H2O+H]+', mode='positive')
    q = _fw_proxy(wl)
    assert q and abs(q['prec'] - (200.0 + _FW_H2O)) < 1e-9 and q['mz'] == [90.0, 180.0]
    assert abs(sum([0.25, 0.25, 0.22, 0.10, 0.10, 0.08]) - 1.0) < 1e-9


def _v9_stage_ice_pkg(pkg_dir, staging, kaggle_input):
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename
    supported = set(sys_tags())
    pkg = _ig_Path(pkg_dir); stg = _ig_Path(staging)
    whls = stg / 'wheels'; whls.mkdir(parents=True, exist_ok=True)
    for entry in pkg.iterdir():
        if entry.name != 'wheels':
            (stg / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    def winfo(p):
        return parse_wheel_filename(p.name[:-4] if p.name.endswith('.ice') else p.name)
    has_rd = False
    for w in sorted((pkg / 'wheels').glob('*.whl*')):
        nm, _, _, tags = winfo(w)
        if not supported.isdisjoint(tags):
            (whls / w.name).symlink_to(w)
            has_rd |= (nm == 'rdkit')
    if has_rd:
        return ()
    for w in sorted(_ig_Path(kaggle_input).rglob('rdkit-2026.3.3-*.whl')):
        if 'rdkit-2026-3-3-wheel' in w.parts and not supported.isdisjoint(winfo(w)[3]):
            (whls / w.name).symlink_to(w)
            print(f'[{_TAG}] ICE+GL staging compatible RDKit wheel: {w.name}', flush=True)
            return ('--any-rdkit',)
    return ('--any-rdkit',)


from math import isfinite
from statistics import fmean, pstdev
NEURAL=('v10','v9','v7_crossphys','v11')
PHYSICS=('iceberg','glacier')
def standardize(ranking, scores):
    finite = {s: scores[s] for s in ranking if scores.get(s) is not None and isfinite(scores[s])}
    if len(finite) < 2:
        return {}
    center = fmean(finite.values())
    spread = pstdev(finite.values())
    return {s: (v - center) / spread if spread > 1e-9 else 0.0 for s, v in finite.items()}

def unanimous_swap(ranking, channels, direct_sim, threshold, identity, formula, *, allow_physics):
    """Promote one same-formula challenger using only the current molecule."""
    if len(ranking) < 2 or direct_sim is None or not isfinite(direct_sim) or direct_sim >= .80:
        return ranking
    leader = ranking[0]
    lead_key, lead_formula = identity(leader), formula(leader)
    if lead_key is None or lead_formula is None:
        return ranking
    active = list(NEURAL)
    covered = [name for name in PHYSICS[:2] if any(
        v is not None and isfinite(v) for v in channels.get(name, {}).values()
    )]
    if covered:
        if not allow_physics or len(covered) != 2:
            return ranking
        active.extend(covered)
    scores = [standardize(ranking, channels.get(name, {})) for name in active]
    if not all(leader in values for values in scores):
        return ranking
    eligible = []
    for rank, candidate in enumerate(ranking[1:], 1):
        key = identity(candidate)
        if key is None or key == lead_key or formula(candidate) != lead_formula:
            continue
        if not all(candidate in values for values in scores):
            continue
        margins = [values[candidate] - values[leader] for values in scores]
        if min(margins) > 0 and min(margins) >= threshold:
            eligible.append((min(margins), fmean(margins), -rank))
    if not eligible:
        return ranking
    rank = -max(eligible)[2]
    return [ranking[rank], leader, *ranking[1:rank], *ranking[rank + 1:]]

def apply_rule(q,order,data,rule,direct,meta,identify,get_formula):
        if direct.get(q,1.)>=.8 or len(order)<2:return order,None
        mode,tau=rule
        if mode.startswith('formula'):
            z=[standardize(order,v) for v in data.values() if v]
            evidence={}
            for sm in order:
                f=get_formula(sm)
                values=[x[sm] for x in z if sm in x]
                if f and values:evidence.setdefault(f,[]).append(fmean(values))
            vals={f:(fmean(v)+max(v))/2 for f,v in evidence.items()}
            if len(vals)<2:return order,None
            fsd=pstdev(vals.values())
            if fsd<=1e-9:return order,None
            center=fmean(vals.values())
            start=1 if mode=='formula_keep' else 0
            idx=sorted(range(start,len(order)),key=lambda i:(-(1/(i+1)+tau*(vals.get(get_formula(order[i]),center)-center)/fsd),i))
            return order[:start]+[order[i] for i in idx],None
        physics=[k for k in ('iceberg','glacier') if data[k]]
        neg_only=meta[q][0]=='negative'
        if neg_only and data['fiora']:physics=['fiora']
        if mode=='unanimous' and len(physics)==1 and physics!=['fiora']:return order,None
        names=(*NEURAL,*physics)
        zs=[standardize(order,data[k]) for k in names]
        leader=order[0];fl=get_formula(leader);key=identify(leader)
        if not fl or not key or not all(leader in z for z in zs[:4]):return order,None
        picks=[]
        for i,sm in enumerate(order[1:],1):
            k=identify(sm)
            if not k or k==key or get_formula(sm)!=fl:continue
            margins=[z[sm]-z[leader] if sm in z and leader in z else None for z in zs]
            if any(v is None for v in margins[:4]):continue
            margin=min(margins[:4])
            if mode=='unanimous':
                if any(v is None or v<=0 or v<tau for v in margins):continue
                margin=min(margins)
            elif margin<tau or sum(v is not None and v>0 for v in margins)<4 or any(v is not None and v<-.5 for v in margins[4:]):
                continue
            picks.append((margin,fmean(v for v in margins if v is not None),-i))
        if not picks:return order,None
        margin,_,idx=max(picks);i=-idx
        return [order[i],leader,*order[1:i],*order[i+1:]],(margin,physics,len(names))



def _q3_sparse_runner(path):
    src=path.read_text()
    a=src.index('def molecule_plan(')
    b=src.index('# ---------------------------------------------------------------------------------------------------- main',a)
    old=src[a:b]
    revised=old.replace("        qm, qp = prep_spectrum(sp)",'''        mz=np.asarray(sp['mz'],float); it=np.asarray(sp['it'],float)
        valid=np.isfinite(mz)&np.isfinite(it)&(mz>0)&(it>0)&(mz<=float(sp['prec'])+2)
        signal=it[valid]
        strong=int(np.count_nonzero(signal>=.02*signal.max())) if len(signal) else 0
        qm, qp = prep_spectrum(sp)''')
    revised=revised.replace("ce_bucket(spectrum_ce(sp))))","ce_bucket(spectrum_ce(sp)),strong))")
    revised=revised.replace('for _, _, ad, ins, ceb in plan:', 'for _, _, ad, ins, ceb, _ in plan:')
    revised=revised.replace('for qm, qp, ad, ins, ceb in plan:', 'for qm, qp, ad, ins, ceb, strong in plan:')
    revised=revised.replace('                sims.append(s)','                sims.append((s,strong))')
    revised=revised.replace('float(np.mean(sims)) if sims else None','sims')
    revised=revised.replace('    return res','''    rich=any(k>=5 for entries in res.values() for _,k in entries)
    return {c:float(np.average([v for v,_ in entries],weights=[
        .25 if rich and k<5 else 1. for _,k in entries])) if entries else None for c,entries in res.items()}''')
    if 'sims.append((s,strong))' not in revised or 'strong))' not in revised or 'for _, _, ad, ins, ceb, _' not in revised:
        raise RuntimeError(f'Unsupported v4g runner layout: {path}')
    patched=src[:a]+revised+src[b:]
    compile(patched,str(path),'exec')
    return patched

def _q3_replace_runner(staged, original, name):
    path=staged/name
    patched=_q3_sparse_runner(original/name)
    if path.is_symlink():path.unlink()
    path.write_text(patched)

def _q3_rank(order,data,sim,formula,form_weight=None,audit=None,negative_only=False):
    if sim is None or not isfinite(sim) or sim>=.80 or len(order)<2:return order
    channels=(*NEURAL,'iceberg','glacier','fiora')
    z=[standardize(order,data.get(k,{})) for k in channels]
    weights=MSAGG_NEG_WEIGHTS if negative_only else MSAGG_WEIGHTS
    total=sum(w for w,v in zip(weights,z) if v)
    if total<=0:return order
    if audit is not None:audit.update(msagg=True,active=sum(bool(v) for v in z))
    raw={sm:sum(w*d.get(sm,0.) for w,d in zip(weights,z))/total for sm in order}
    pred=standardize(order,raw)
    prior=standardize(order,{s:1/_ig_math.sqrt(i+1) for i,s in enumerate(order)})
    grouped={}
    for i,sm in enumerate(order):
        k=formula(sm)
        if k and (i or sim<MSAGG_SHIELD):grouped.setdefault(k,[]).append(i)
    result=list(order)
    for slots in grouped.values():
        ordered=sorted(slots,key=lambda i:(-(prior.get(order[i],0.)+MSAGG_ALPHA*pred.get(order[i],0.)),i))
        for dst,source in zip(slots,ordered):result[dst]=order[source]
    if form_weight is not None and sim<MSAGG_SHIELD:
        groups={}
        for sm in result:
            k=formula(sm)
            if k and sm in pred:groups.setdefault(k,[]).append(pred[sm])
        ev={k:(fmean(v)+max(v))/2 for k,v in groups.items()}
        if len(ev)>1 and pstdev(ev.values())>1e-9:
            mu,sd=fmean(ev.values()),pstdev(ev.values())
            if audit is not None:audit["formula"]=True
            result=[result[i] for i in sorted(range(len(result)),key=lambda i:(-(1/(i+1)+form_weight*(ev.get(formula(result[i]),mu)-mu)/sd),i))]
    return result



def _q3_stack(order,data,sim,formula,identity,negative_only,swap_enabled,form_weight,audit=None):
    result=_q3_rank(order,data,sim,formula,form_weight,audit,negative_only)
    if not swap_enabled or sim is None or not isfinite(sim) or sim>=SWAP_SIM_SHIELD or len(result)<2:
        return result
    def covered(channel):
        return any(v is not None and isfinite(v) for v in data.get(channel,{}).values())
    physics=[k for k in ('iceberg','glacier') if covered(k)]
    if negative_only and covered('fiora'):
        physics=['fiora']
    if len(physics)==1 and physics!=['fiora']:
        return result
    keys=(*NEURAL,*physics)
    scores=[standardize(result,data.get(k,{})) for k in keys]
    lead=result[0];key=identity(lead);form=formula(lead)
    if not key or not form or not all(lead in channel for channel in scores):
        return result
    picks=[]
    for i,sm in enumerate(result[1:],1):
        ident=identity(sm)
        if not ident or ident==key or formula(sm)!=form or not all(sm in channel for channel in scores):
            continue
        margins=[channel[sm]-channel[lead] for channel in scores]
        if min(margins)>=SWAP_TAU and min(margins)>0:
            picks.append((min(margins),fmean(margins),-i))
    if not picks:
        return result
    margin,_,idx=max(picks);i=-idx
    if audit is not None:audit.update(swap=True,swap_active=len(keys),margin=margin)
    return [result[i],lead,*result[1:i],*result[i+1:]]



def _q4_selftest():
    order=['lead','other','third','tail']
    def form(x):return 'A' if x in ('lead','other') else 'B'
    data={k:dict(zip(order,[-2.,3.,1.,0.])) for k in (*NEURAL,'iceberg','glacier','fiora')}
    receipt={}
    real=_q3_stack(order,data,.35,form,str,False,ENABLE_UNANIMOUS_SWAP,MSAGG_FORM_W,receipt)
    if sorted(real)!=sorted(order) or real==order or not receipt.get('msagg'):
        raise RuntimeError('Q4 low-sim sqrt path failed')
    if bool(receipt.get('formula'))!=bool(MSAGG_FORM_W):
        raise RuntimeError('Q4 formula toggle fixture failed')
    for k in ('iceberg','glacier'):data[k]={t:float('nan') for t in order}
    neg=_q3_stack(order,data,.45,form,str,True,ENABLE_UNANIMOUS_SWAP,MSAGG_FORM_W,{})
    if sorted(neg)!=sorted(order):
        raise RuntimeError('Q4 negative finite-channel fixture failed')
    if any(_q3_stack(order,data,sim,form,str,True,ENABLE_UNANIMOUS_SWAP,MSAGG_FORM_W,{})!=order for sim in (.80,None)):
        raise RuntimeError('Q4 shield fixture failed')
    same_formula=form
    evidence={k:dict(zip(order,[0.,.55,2.,-2.])) for k in NEURAL}
    swapped={}
    _q3_stack(order,evidence,.50,same_formula,str,False,True,None,swapped)
    if not swapped.get('swap') or swapped.get('swap_active')!=4:
        raise RuntimeError('Q6 four-channel swap fixture failed')
    for sim in (.75,.80,None):
        receipt={}
        ranked=_q3_stack(order,evidence,sim,same_formula,str,False,True,None,receipt)
        if receipt.get('swap') or ranked!=_q3_rank(order,evidence,sim,same_formula):
            raise RuntimeError('Q6 swap shield fixture failed')
        if sim in (.80,None) and ranked!=order:
            raise RuntimeError('Q6 MS-AGG shield fixture failed')
    print('SUBQ6_UNLOCKED_SELFTEST_PASS|shield=0.80|swap=True|swap_shield=0.70|tau=0.30',flush=True)


def _run_e143():
    _t0 = _ig_time.time()
    _e143_selftest()
    _is_rerun = bool(_ig_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _root = _ig_Path('/kaggle/working')
    _sub_path = _root / 'submission.csv'
    _assets = _ig_Path('/kaggle/input')
    _audit = {
        'tag': _TAG, 'status': 'init', 'is_rerun': _is_rerun, 'six_scorer': True,
        'force_lock_r1': _FORCE_LOCK_R1, 'step6_keep1': True,
        'pos_lams': [0.25, 0.25, 0.22, 0.10, 0.10, 0.08], 'neg_lams': [0.48, 0.22, 0.16, 0.14], 'gl_policy': 'H1N1',
        'n_total': 0, 'n_lib_protected': 0, 'n_v10_scored': 0, 'n_v9_scored': 0, 'n_cp_scored': 0, 'n_v11_scored': 0,
        'n_virt_imputed': 0, 'fc_changed': 0, 'fc_r1_moved': 0, 'n_ice_scored': 0, 'n_gl_scored': 0,
        'n_5p_reranked': 0, 'n_5p_r1_moved': 0, 'n_pos_fused': 0, 'n_neg_fused': 0, 'errors': 0,
    }
    def _q1_timed(name, scorer, *args, **kwargs):
        started=_ig_time.monotonic()
        try:
            return scorer(*args,**kwargs)
        except Exception as exc:
            raise RuntimeError(f'Q1 channel {name} failed') from exc
        finally:
            _audit[f'dt_{name}']=round(_ig_time.monotonic()-started,3)

    try:
        _nb_t0 = globals().get('NB_T0', None)
        _left_s = (8.25 * 3600.0 - (_ig_time.time() - float(_nb_t0)) - 300.0) if isinstance(_nb_t0, (int, float)) else 3600.0
        _audit['session_left_s'] = round(_left_s, 1)
        if _left_s < 240.0 and _is_rerun:
            _audit['status'] = 'skipped_session_guard'
            return

        # 1. Resolve checkpoints, kits, and metadata tables
        _v10_hits=[_q1_mounts['v10-fwdfrag']/'final_v10_fwdfrag.pt']
        _v10_cv_hits=[_q1_mounts['v10-fwdfrag']/'best_validation_v10_fwdfrag.pt']
        _v9_hits=[_q1_mounts['v9-fwdfrag']/'final_v9_fwdfrag.pt']
        _cp_hits=[_q1_mounts['v7-crossphys']/'final_crossphys.pt']
        _v7g_hits=[_q1_mounts['v7-xinst']/'v7_g_xinst_final/final_model.pt']
        _v11_cv_hits=[_q1_mounts['v11-isomercross']/'best_validation_v11_isomercross.pt']
        _v11_fn_hits=[_q1_mounts['v11-isomercross']/'final_v11_isomercross.pt']
        assert _v10_hits and _v9_hits and _cp_hits and _v7g_hits and _v11_cv_hits
        _v10_ckpts = [_v10_hits[0]] + ([_v10_cv_hits[0]] if _v10_cv_hits else [])
        _v11_ckpts = [(_v11_cv_hits[0], 0.60), (_v11_fn_hits[0], 0.40)] if _v11_fn_hits else [(_v11_cv_hits[0], 1.0)]
        _audit['n_v10_seeds'] = len(_v10_ckpts)
        _audit['n_v11_seeds'] = len(_v11_ckpts)
        for _p in (str(_ig_Path(_v11_cv_hits[0]).parent), str(_ig_Path(_v10_hits[0]).parent),
                   str(_ig_Path(_v9_hits[0]).parent), str(_ig_Path(_cp_hits[0]).parent),
                   str(_ig_Path(_v7g_hits[0]).parent.parent)):
            if _p not in _ig_sys.path:
                _ig_sys.path.insert(0, _p)
        import magma_v2_kit as _mk, v6_phys_kit as _v6k, v7_xinst_kit as _v7k
        import v7_crossphys_kit as _v7c, v9_fwdfrag_kit as _v9k, v10_fwdfrag_kit as _v10k, v11_isomer_crossphys_kit as _v11k

        _gl_pkg,_ice_pkg=str(_q1_physics['gl']),str(_q1_physics['ice'])
        for _p in (_gl_pkg, _ice_pkg):
            if _p not in _ig_sys.path: _ig_sys.path.insert(0, _p)
        import gl_fuse as _gl_fuse, fuse as _ice_fuse

        _comp = globals().get('COMP', None)
        _test_pq = str(_ig_Path(str(_comp)) / 'test.parquet') if (_comp is not None and (_ig_Path(str(_comp)) / 'test.parquet').is_file()) else str(
            sorted([p for p in _assets.rglob('test.parquet') if 'sample_submission' not in str(p)],
                   key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))))[0])
        _test_df = _ig_pd.read_parquet(_test_pq)
        _sub_orig = _ig_pd.read_csv(_sub_path, dtype=str, keep_default_na=False)
        _col = 'smiles' if 'smiles' in _sub_orig.columns else 'predicted_smiles'
        _audit['n_total'] = len(_sub_orig)

        _lm = {}
        _direct_lib_sim = {}
        _evp = _root / 'frozen_candidate_evidence.parquet'
        if _evp.is_file():
            _evdf = _ig_pd.read_parquet(_evp, columns=['molecule_id', 'library_max', 'processed'])
            _direct_lib_sim = {str(k):float(v) for k,v in _evdf.loc[_evdf.processed].groupby('molecule_id').library_max.max().items()}
            _lm = {str(k): float(v) for k, v in _evdf.groupby('molecule_id')['library_max'].max().items()}
        _lm_g = globals().get('LIB_MAX', None)
        if isinstance(_lm_g, dict):
            for _k, _v in _lm_g.items(): _lm[str(_k)] = max(_lm.get(str(_k), 0.0), float(_v))

        _qrows = {}
        for _r in _test_df.itertuples(index=False):
            _qrows.setdefault(str(_r.molecule_id), []).append(_r)
        @_ig_lru(maxsize=None)
        def _identify(smi):
            m = _ig_Chem.MolFromSmiles(smi) if smi else None
            if m is None: return '', ''
            k = _ig_Chem.MolToInchiKey(m)[:14]
            return k, _ig_rdmd.CalcMolFormula(m)

        # 2. Collect ALL Top-25 candidates + shared molecule/graph/cleavage/elem caches
        _all_cands_by_mid, _seps_by_mid, _top25_by_mid = {}, {}, {}
        _lib_protected_mids = set()
        for _row in _sub_orig.itertuples(index=False):
            _mid = str(_row.molecule_id)
            _raw = str(getattr(_row, _col))
            _sep = ';' if ';' in _raw else ' '
            _seps_by_mid[_mid] = _sep
            _cands = [s.strip() for s in _raw.split(_sep) if s.strip()]
            _all_cands_by_mid[_mid] = _cands
            if _lm.get(_mid, 0.0) >= _LIB_GUARD:
                _lib_protected_mids.add(_mid)
                _audit['n_lib_protected'] += 1
            if len(_cands) >= 2:
                _top25_by_mid[_mid] = _cands[:25]
        if not _is_rerun and len(_top25_by_mid) > 12:
            _smoke_mids = [m for m, cs in _top25_by_mid.items() if len(set(cs)) >= 2 and cs[0] != 'C']
            _top25_by_mid = {m: _top25_by_mid[m] for m in (_smoke_mids[:12] if _smoke_mids else list(_top25_by_mid.keys())[:12])}

        _dev = 'cuda' if _ig_torch.cuda.is_available() else 'cpu'
        _v7_amp = (_dev == 'cuda')
        _v7_dtype = _ig_torch.bfloat16 if (_v7_amp and _ig_torch.cuda.is_bf16_supported()) else _ig_torch.float16
        _dummy_g = _v6k.smiles_to_graph('C', max_atoms=96)
        _gcache, _fcache, _fcache255, _fcache256, _elcache, _ftcache = {}, {}, {}, {}, {}, {}
        for _cs in _top25_by_mid.values():
            for _s in _cs:
                if _s not in _fcache:
                    _fi = _mk.enumerate_cleavage_v2(str(_s), return_masks=True)
                    _fcache[_s] = _fi
                    _mol = _ig_Chem.MolFromSmiles(str(_s))
                    if _fi is not None and _mol is not None:
                        _elcache[_s] = _ig_np.array([_v6k.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in _mol.GetAtoms()][:int(_fi['n_atoms'])], dtype=_ig_np.uint8)
                    else:
                        _elcache[_s] = _ig_np.zeros(1, dtype=_ig_np.uint8)
                if _s not in _gcache:
                    _gcache[_s] = _v6k.smiles_to_graph(str(_s), max_atoms=96)

        _q1_tick=_ig_time.monotonic()
        try:
            # 3A. Score ALL Top-25 candidates with 2-Seed V10-TIMS-FwdFrag-GPS-Rearrange (FINAL + CV Ep20, 14-ch atom-gated)
            _v10_out, _v9_out, _cp_out = {}, {}, {}
            _v10_accum = {}
            for _v10_p in _v10_ckpts:
                _v10ck = _ig_torch.load(_v10_p, map_location=_dev, weights_only=False)
                _v10net = _v10k.V10TimsFwdFragGPS(_v10ck['cfg']).to(_dev)
                _v10net.load_state_dict(_v10ck['state_dict'], strict=True); _v10net.eval()
                with _ig_torch.inference_mode():
                    for _mid, _cs in _top25_by_mid.items():
                        _rows = _qrows.get(_mid, [])[:32]
                        if not _rows: continue
                        _gs, _vg = [], []
                        for _s in _cs:
                            _g = _gcache.get(_s)
                            if _g is None: _gs.append(_dummy_g); _vg.append(False)
                            else: _gs.append(_g); _vg.append(True)
                        if sum(_vg) < 2: continue
                        _K = len(_cs)
                        _gb = _v6k.collate_graphs(_gs, _ig_torch.device(_dev))
                        with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                            _H10, _av10, _gm10, _adj10, _ae10 = _v10net.encode_graphs(_gb, edge_drop=0.0)
                        _Ag10 = _H10.shape[1]
                        _mr_l, _ff_l, _fm_l, _el_l, _fn_l = [], [], [], [], []
                        for _s in _cs:
                            _fi10 = _fcache.get(_s)
                            if _fi10 is not None and len(_fi10['mass']) > 255:
                                if _s not in _fcache255:
                                    _fcache255[_s] = _mk.enumerate_cleavage_v2(str(_s), max_frags_out=255, return_masks=True)
                                _fi10 = _fcache255[_s]
                            _mr, _ff, _fm, _fn = _v10k.build_frag_tensors_v10(_fi10, max_atoms=_Ag10, max_frags=256)
                            _mr_l.append(_mr); _ff_l.append(_ff); _fm_l.append(_fm); _el_l.append(_elcache[_s]); _fn_l.append(_fn)
                        _max_k = max(max(_fn_l), 1)
                        _mret_t = _ig_torch.zeros((_K, _max_k, _Ag10), dtype=_ig_torch.float32, device=_dev)
                        _fft_t = _ig_torch.zeros((_K, _max_k, 11), dtype=_ig_torch.float32, device=_dev)
                        _fvt_t = _ig_torch.zeros((_K, _max_k), dtype=_ig_torch.bool, device=_dev)
                        for _ci in range(_K):
                            _fn = _fn_l[_ci]
                            if _fn > 0:
                                _mret_t[_ci, :_fn, :_Ag10] = _ig_torch.from_numpy(_mr_l[_ci][:, :_Ag10]).to(_dev)
                                _fft_t[_ci, :_fn] = _ig_torch.from_numpy(_ff_l[_ci]).to(_dev)
                                _fvt_t[_ci, :_fn] = True
                        _cgroups = _ig_dd(list)
                        for _r in _rows:
                            try:
                                _prec = float(_r.precursor_mz)
                                if not _ig_np.isfinite(_prec) or _prec <= 0: continue
                                _mz = _v6k.array_value(_r.ms2_mzs).astype(_ig_np.float64)
                                _it = _v6k.array_value(_r.ms2_normalized_intensities).astype(_ig_np.float64)
                                if len(_mz) != len(_it) or len(_mz) < 2: continue
                                _ad = str(getattr(_r, 'adduct', '') or '')
                                _aid = _v6k.adduct_to_index(_ad)
                                _pol_f = _v6k.parse_pol(getattr(_r, 'ionization_mode', ''), _ad)
                                _pol_i = 1 if _pol_f >= 0.0 else -1
                                _cev, _cek = _v6k.parse_ce(getattr(_r, 'collision_energy_ev', None))
                                _cgroups[(_ad, _aid, round(float(_cev) / 5.0) * 5.0, int(_cek > 0.5), _pol_i, round(_prec, 1))].append((_mz, _it, _prec))
                            except Exception:
                                continue
                        if not _cgroups: continue
                        _sc10_tot = _ig_np.zeros(_K, dtype=_ig_np.float64); _nsp10 = 0
                        for (_ad, _aid, _cer, _cki, _pol_i, _prr), _spl in _cgroups.items():
                            _, _ch_act = _v10k.get_ion_channel_offsets_v10(_ad, _pol_i)
                            with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                                _c10 = _v10net.encode_condition(
                                    _ig_torch.full((_K,), _aid, dtype=_ig_torch.long, device=_dev),
                                    _ig_torch.full((_K,), float(_cer), dtype=_ig_torch.float32, device=_dev),
                                    _ig_torch.full((_K,), float(_cki), dtype=_ig_torch.float32, device=_dev),
                                    _ig_torch.full((_K,), float(_pol_i), dtype=_ig_torch.float32, device=_dev),
                                    _ig_torch.ones((_K,), dtype=_ig_torch.float32, device=_dev),
                                    _ig_torch.full((_K,), float(_prr), dtype=_ig_torch.float32, device=_dev),
                                )
                                _p10 = _v10net.predict_from_graph_tokens(
                                    _H10, _av10, _gm10, _adj10, _ae10, _mret_t, _fft_t, _fvt_t, _c10,
                                    _ig_torch.from_numpy(_ch_act).to(_dev).unsqueeze(0).expand(_K, -1))
                            _p10_np = _p10.float().cpu().numpy()
                            _fg_l = [_v10k.compute_frag_channel_gate(_mr_l[_ci], _el_l[_ci], _ch_act)[0] if _fn_l[_ci] > 0 else None for _ci in range(_K)]
                            for _mz, _it, _prec in _spl:
                                for _ci in range(_K):
                                    if _fn_l[_ci] == 0: continue
                                    _, _c75, _, _ = _v10k.score_forward_v10_multi_metric(
                                        _mz, _it, _prec, _pol_i, _ad, _fm_l[_ci], _fg_l[_ci], _p10_np[_ci, :_fn_l[_ci], :],
                                        ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002)
                                    _sc10_tot[_ci] += _c75
                                _nsp10 += 1
                        if _nsp10 > 0:
                            _acc = _v10_accum.setdefault(_mid, {})
                            for _i, _s in enumerate(_cs):
                                if _vg[_i]:
                                    _acc[_s] = _acc.get(_s, 0.0) + float(_sc10_tot[_i] / _nsp10) / len(_v10_ckpts)
                                elif _s not in _acc:
                                    _acc[_s] = None
                del _v10net, _v10ck
                if _dev == 'cuda': _ig_torch.cuda.empty_cache()
            _v10_out = _v10_accum
            _audit['n_v10_scored'] = len(_v10_out)

        except Exception as _channel_error:
            raise RuntimeError('Q1 channel v10 failed') from _channel_error
        finally:
            _audit['dt_v10']=round(_ig_time.monotonic()-_q1_tick,3)
        _q1_tick=_ig_time.monotonic()
        try:
            # 3B. Score ALL Top-25 candidates with V9-TIMS-FwdFrag-Coalesced (+0.004 causal Public LB proof!)
            _v9ck = _ig_torch.load(_v9_hits[0], map_location=_dev, weights_only=False)
            _v9net = _v9k.V9TimsFwdFrag(_v9ck['cfg']).to(_dev)
            _v9net.load_state_dict(_v9ck['state_dict'], strict=True); _v9net.eval()
            with _ig_torch.inference_mode():
                for _mid, _cs in _top25_by_mid.items():
                    _rows = _qrows.get(_mid, [])[:32]
                    if not _rows: continue
                    _gs, _vg = [], []
                    for _s in _cs:
                        _g = _gcache.get(_s)
                        if _g is None: _gs.append(_dummy_g); _vg.append(False)
                        else: _gs.append(_g); _vg.append(True)
                    if sum(_vg) < 2: continue
                    _K = len(_cs)
                    _gb = _v6k.collate_graphs(_gs, _ig_torch.device(_dev))
                    with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                        _H9, _av9, _gm9, _adj9 = _v9net.encode_graphs(_gb, edge_drop=0.0)
                    _Ag9 = _H9.shape[1]
                    _mr_l, _ff_l, _fm_l, _fn_l = [], [], [], []
                    for _s in _cs:
                        _fi9 = _fcache.get(_s)
                        if _fi9 is not None and len(_fi9['mass']) > 256:
                            if _s not in _fcache256:
                                _fcache256[_s] = _mk.enumerate_cleavage_v2(str(_s), max_frags_out=256, return_masks=True)
                            _fi9 = _fcache256[_s]
                        _mr, _ff, _fm, _fn = _v9k.build_frag_tensors_from_finfo(_fi9, max_atoms=_Ag9, max_frags=256)
                        _mr_l.append(_mr); _ff_l.append(_ff); _fm_l.append(_fm); _fn_l.append(_fn)
                    _max_k = max(max(_fn_l), 1)
                    _mret_t = _ig_torch.zeros((_K, _max_k, _Ag9), dtype=_ig_torch.float32, device=_dev)
                    _fft_t = _ig_torch.zeros((_K, _max_k, 10), dtype=_ig_torch.float32, device=_dev)
                    _fvt_t = _ig_torch.zeros((_K, _max_k), dtype=_ig_torch.bool, device=_dev)
                    for _ci in range(_K):
                        _fn = _fn_l[_ci]
                        if _fn > 0:
                            _mret_t[_ci, :_fn, :_Ag9] = _ig_torch.from_numpy(_mr_l[_ci][:, :_Ag9]).to(_dev)
                            _fft_t[_ci, :_fn] = _ig_torch.from_numpy(_ff_l[_ci]).to(_dev)
                            _fvt_t[_ci, :_fn] = True
                    _cgroups = _ig_dd(list)
                    for _r in _rows:
                        try:
                            _prec = float(_r.precursor_mz)
                            if not _ig_np.isfinite(_prec) or _prec <= 0: continue
                            _mz = _v6k.array_value(_r.ms2_mzs).astype(_ig_np.float64)
                            _it = _v6k.array_value(_r.ms2_normalized_intensities).astype(_ig_np.float64)
                            if len(_mz) != len(_it) or len(_mz) < 2: continue
                            _ad = str(getattr(_r, 'adduct', '') or '')
                            _aid = _v6k.adduct_to_index(_ad)
                            _pol_f = _v6k.parse_pol(getattr(_r, 'ionization_mode', ''), _ad)
                            _pol_i = 1 if _pol_f >= 0.0 else -1
                            _cev, _cek = _v6k.parse_ce(getattr(_r, 'collision_energy_ev', None))
                            _cgroups[(_ad, _aid, round(float(_cev) / 5.0) * 5.0, int(_cek > 0.5), _pol_i, round(_prec, 1))].append((_mz, _it, _prec))
                        except Exception:
                            continue
                    if not _cgroups: continue
                    _sc9_tot = _ig_np.zeros(_K, dtype=_ig_np.float64); _nsp9 = 0
                    for (_ad, _aid, _cer, _cki, _pol_i, _prr), _spl in _cgroups.items():
                        _, _ch_act = _v9k.get_ion_channel_offsets(_ad, _pol_i)
                        with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                            _c9 = _v9net.encode_condition(
                                _ig_torch.full((_K,), _aid, dtype=_ig_torch.long, device=_dev),
                                _ig_torch.full((_K,), float(_cer), dtype=_ig_torch.float32, device=_dev),
                                _ig_torch.full((_K,), float(_cki), dtype=_ig_torch.float32, device=_dev),
                                _ig_torch.full((_K,), float(_pol_i), dtype=_ig_torch.float32, device=_dev),
                                _ig_torch.ones((_K,), dtype=_ig_torch.float32, device=_dev),
                                _ig_torch.full((_K,), float(_prr), dtype=_ig_torch.float32, device=_dev),
                            )
                            _p9 = _v9net.predict_from_graph_tokens(_H9, _av9, _gm9, _adj9, _mret_t, _fft_t, _fvt_t, _c9,
                                                                   _ig_torch.from_numpy(_ch_act).to(_dev).unsqueeze(0).expand(_K, -1))
                        _p9_np = _p9.float().cpu().numpy()
                        for _mz, _it, _prec in _spl:
                            for _ci in range(_K):
                                if _fn_l[_ci] == 0: continue
                                _c75, _, _ = _v9k.score_forward_merged_stein_scott(
                                    _mz, _it, _prec, _pol_i, _ad, _fm_l[_ci], _p9_np[_ci, :_fn_l[_ci], :],
                                    ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002, mz_pow=0.75)
                                _sc9_tot[_ci] += _c75
                            _nsp9 += 1
                    if _nsp9 > 0:
                        _v9_out[_mid] = {_s: (float(_sc9_tot[_i] / _nsp9) if _vg[_i] else None) for _i, _s in enumerate(_cs)}
            del _v9net, _v9ck
            if _dev == 'cuda': _ig_torch.cuda.empty_cache()
            _audit['n_v9_scored'] = len(_v9_out)

        except Exception as _channel_error:
            raise RuntimeError('Q1 channel v9 failed') from _channel_error
        finally:
            _audit['dt_v9']=round(_ig_time.monotonic()-_q1_tick,3)
        _q1_tick=_ig_time.monotonic()
        try:
            # 3C. Score ALL Top-25 candidates with V7-CrossPhys (Peak-Atom Cleavage Cross-Attention)
            _gck = _ig_torch.load(_v7g_hits[0], map_location=_dev, weights_only=True)
            _gnet = _v7k.V7GraphXInst(_gck['cfg']).to(_dev); _gnet.load_state_dict(_gck['state_dict'], strict=True); _gnet.eval()
            _cpck = _ig_torch.load(_cp_hits[0], map_location=_dev, weights_only=False)
            _cphead = _v7c.V7CrossPhysHead(**_cpck['cfg']).to(_dev); _cphead.load_state_dict(_cpck['state_dict'], strict=True); _cphead.eval()
            _P_CP = 48
            with _ig_torch.inference_mode():
                for _mid, _cs in _top25_by_mid.items():
                    _rows = _qrows.get(_mid, [])[:32]
                    if not _rows: continue
                    _vrecs48 = []
                    for _r in _rows:
                        try:
                            _prec = float(_r.precursor_mz)
                            if not _ig_np.isfinite(_prec) or _prec <= 0: continue
                            _mz = _v6k.array_value(_r.ms2_mzs).astype(_ig_np.float64)
                            _it = _v6k.array_value(_r.ms2_normalized_intensities).astype(_ig_np.float64)
                            if len(_mz) != len(_it) or len(_mz) < 3: continue
                            _add = str(getattr(_r, 'adduct', '') or '')
                            _pol_f = _v6k.parse_pol(getattr(_r, 'ionization_mode', ''), _add)
                            _pol_i = 1 if _pol_f >= 0.0 else -1
                            _cev, _cek = _v6k.parse_ce(getattr(_r, 'collision_energy_ev', None))
                            _meta4 = _v6k.build_meta_v4(_prec, _cev, _cek, _pol_f)
                            _aid = _v6k.adduct_to_index(_add)
                            _m48, _i48 = _mz, _it
                            if len(_m48) > _P_CP:
                                _top = _ig_np.argsort(-_i48)[:_P_CP]; _top.sort()
                                _m48, _i48 = _m48[_top], _i48[_top]
                            _L48 = len(_m48); _pk48 = _ig_np.zeros((_P_CP, 4), dtype=_ig_np.float32)
                            if _L48 > 0:
                                _pk48[:_L48, 0] = (_m48 / 1000.0).astype(_ig_np.float32)
                                _pk48[:_L48, 1] = _ig_np.sqrt(_ig_np.clip(_i48, 0.0, 1.0)).astype(_ig_np.float32)
                                _pk48[:_L48, 2] = (_ig_np.log1p(100.0 * _ig_np.clip(_i48, 0.0, 1.0)) / _ig_math.log1p(100.0)).astype(_ig_np.float32)
                                _pk48[:_L48, 3] = (_ig_np.maximum(0.0, _prec - _m48) / 1000.0).astype(_ig_np.float32)
                            _vrecs48.append((_pk48, _L48, _meta4, _aid, _m48, _i48, _prec, _pol_i, _add))
                            if len(_vrecs48) >= 16: break
                        except Exception:
                            continue
                    if not _vrecs48: continue
                    _gs, _vg = [], []
                    for _s in _cs:
                        _g = _gcache.get(_s)
                        if _g is None: _gs.append(_dummy_g); _vg.append(False)
                        else: _gs.append(_g); _vg.append(True)
                    if sum(_vg) < 2: continue
                    _gb = _v6k.collate_graphs(_gs, _ig_torch.device(_dev))
                    with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                        _ha, _av, _, _, _ = _v7c.extract_v7g_graph_tokens(_gnet, _gb)
                    _ha_f = _ha.float(); _K = len(_cs); _Ag = _ha_f.shape[1]
                    _unseen_f = [s for s in _cs if s not in _ftcache]
                    if _unseen_f:
                        _ft_arr, _ = _v6k.parse_formula_targets([_identify(s)[1] for s in _unseen_f])
                        for _si, _ss in enumerate(_unseen_f): _ftcache[_ss] = _ft_arr[_si]
                    _ft_c = _ig_torch.from_numpy(_ig_np.stack([_ftcache[s] for s in _cs], axis=0)).to(_dev, dtype=_ig_torch.float32)
                    _x4 = _ig_torch.from_numpy(_ig_np.stack([v[0] for v in _vrecs48])).to(_dev)
                    _l4 = _ig_torch.tensor([v[1] for v in _vrecs48], device=_dev, dtype=_ig_torch.long)
                    _m4 = _ig_torch.from_numpy(_ig_np.stack([v[2] for v in _vrecs48])).to(_dev)
                    _a4 = _ig_torch.tensor([v[3] for v in _vrecs48], device=_dev, dtype=_ig_torch.long)
                    with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                        _hp_b, _pv_b, _, _, _, _fp_b, _ql_b = _v7c.extract_v7g_tokens(_gnet, _x4, _l4, _m4, _a4)
                    _wq4 = _ig_torch.softmax(_ql_b.float(), dim=0).cpu().numpy()
                    _sccp = _ig_np.zeros(_K, dtype=_ig_np.float64)
                    for _bi, (_pk48, _L48, _meta4, _aid, _m48, _i48, _prec, _pol_i, _add) in enumerate(_vrecs48):
                        _fl1 = (_fp_b[_bi:_bi+1].float() - _ft_c).abs().mean(dim=-1)
                        _pf_np = _ig_np.zeros((_K, _P_CP, _Ag, 6), dtype=_ig_np.float32)
                        _pp_np = _ig_np.zeros((_K, _P_CP, 4), dtype=_ig_np.float32)
                        _ms_np = _ig_np.zeros((_K, 4), dtype=_ig_np.float32)
                        _cm_np = _ig_np.zeros((_K, 3), dtype=_ig_np.float32)
                        for _ci, _s in enumerate(_cs):
                            _fi = _fcache.get(_s)
                            _na = min(_Ag, int(_fi['n_atoms'])) if _fi is not None else 0
                            _cal, _raw_m, _cov1, _fexp = _mk.score_spectrum_magma_v2(_m48, _i48, _prec, _pol_i, _add, _fi, ppm_sigma=7.0)
                            _ms_np[_ci] = [_cal, _raw_m, _cov1, _fexp]
                            _nf = float(len(_fi['mass'])) if _fi is not None else 0.0
                            _nr = float(_fi['n_rings']) if _fi is not None else 0.0
                            _cm_np[_ci] = [_ig_math.log1p(max(_na, 1)) / 4.5, _ig_math.log1p(_nr) / 2.5, _ig_math.log1p(_nf / max(_prec - 55.0, 100.0))]
                            if _L48 > 0 and _na > 0:
                                _pf, _pp = _mk.build_peak_atom_cleavage_features(_m48, _prec, _pol_i, _add, _fi, int(_fi['n_atoms']), ppm_sigma=7.0)
                                _pf_np[_ci, :_L48, :_na, :] = _pf[:, :_na, :]; _pp_np[_ci, :_L48, :] = _pp
                        _ms_t = _ig_torch.from_numpy(_ms_np).to(_dev); _cm_t = _ig_torch.from_numpy(_cm_np).to(_dev)
                        _cphys = _ig_torch.cat([_ms_t, (_fl1.clamp_max(5.0) / 5.0).unsqueeze(-1), _cm_t], dim=-1)
                        _hp_r = _hp_b[_bi:_bi+1].float().expand(_K, _P_CP, -1); _pv_r = _pv_b[_bi:_bi+1].expand(_K, _P_CP)
                        with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                            _scc, _ = _cphead(_hp_r, _pv_r, _ha_f, _av, _ig_torch.from_numpy(_pf_np).to(_dev), _ig_torch.from_numpy(_pp_np).to(_dev), _cphys, _ms_t[:, 0])
                        _sccp += float(_wq4[_bi]) * _scc.float().cpu().numpy()
                    _cp_out[_mid] = {_s: (float(_sccp[_i]) if _vg[_i] else None) for _i, _s in enumerate(_cs)}
            del _gnet, _gck, _cphead, _cpck
            if _dev == 'cuda': _ig_torch.cuda.empty_cache()
            _audit['n_cp_scored'] = len(_cp_out)

        except Exception as _channel_error:
            raise RuntimeError('Q1 channel v7 failed') from _channel_error
        finally:
            _audit['dt_v7']=round(_ig_time.monotonic()-_q1_tick,3)
        _q1_tick=_ig_time.monotonic()
        try:
            # 3D. Score ALL Top-25 candidates with 2-Seed V11-MultiSpec-IsomerCrossPhys-GPS (0.60*CV + 0.40*FINAL)
            # Reuses _gcache & _fcache (only re-runs enumerate_cleavage_v2(..., max_frags_out=191) for >191-frag mols for bit-exact parity!)
            _fcache191 = {}
            _v11_sum, _v11_wsum = {}, {}
            for _v11_p, _v11_w in _v11_ckpts:
                _v11ck = _ig_torch.load(_v11_p, map_location=_dev, weights_only=False)
                _v11net = _v11k.V11MultiSpecIsomerCrossPhys(_v11ck['cfg']).to(_dev)
                _v11net.load_state_dict(_v11ck['state_dict'], strict=True); _v11net.eval()
                with _ig_torch.inference_mode():
                    for _mid, _cs in _top25_by_mid.items():
                        _rows = _qrows.get(_mid, [])[:32]
                        if not _rows or len(_cs) < 2: continue
                        _aids, _pols, _ces, _ceks, _precs, _mzs, _its = [], [], [], [], [], [], []
                        for _r in _rows:
                            try:
                                _prec = float(_r.precursor_mz)
                                if not _ig_np.isfinite(_prec) or _prec <= 0: continue
                                _mz = _v6k.array_value(_r.ms2_mzs).astype(_ig_np.float64)
                                _it = _v6k.array_value(_r.ms2_normalized_intensities).astype(_ig_np.float64)
                                if len(_mz) != len(_it) or len(_mz) < 2: continue
                                _ad = str(getattr(_r, 'adduct', '') or '')
                                _aid = _v6k.adduct_to_index(_ad)
                                _pol_i = 1 if _v6k.parse_pol(getattr(_r, 'ionization_mode', ''), _ad) >= 0.0 else -1
                                _cev, _cek = _v6k.parse_ce(getattr(_r, 'collision_energy_ev', None))
                                _aids.append(_aid); _pols.append(_pol_i); _ces.append(_cev); _ceks.append(_cek)
                                _precs.append(_prec); _mzs.append(_mz); _its.append(_it)
                            except Exception:
                                continue
                        if not _aids: continue
                        _gs, _vg = [], []
                        for _s in _cs:
                            _g = _gcache.get(_s)
                            if _g is None: _gs.append(_dummy_g); _vg.append(False)
                            else: _gs.append(_g); _vg.append(True)
                        if sum(_vg) < 2: continue
                        _K = len(_cs)
                        _sel = _v11k.select_diverse_spectra_indices(_aids, _pols, _ces, [1]*len(_aids), max_specs=4, rng=None)
                        _sps = [(_mzs[i], _its[i], _precs[i], _aids[i], _pols[i], _ces[i], _ceks[i], 1.0) for i in _sel]
                        _pk = _v11k.pack_multi_spectra_peaks(_sps, max_specs=4, peaks_per_spec=32, obs_min_rel=0.002)
                        _mpl = max(int(_pk['pk_valid'].sum()), 1)
                        _sb = {k: _ig_torch.from_numpy(v[:_mpl]).unsqueeze(0).to(_dev) for k, v in _pk.items()}
                        _gb = _v6k.collate_graphs(_gs, _ig_torch.device(_dev))
                        _frags = []
                        for _s in _cs:
                            _fi11 = _fcache.get(_s)
                            if _fi11 is not None and len(_fi11['mass']) > 191:
                                if _s not in _fcache191:
                                    _fcache191[_s] = _mk.enumerate_cleavage_v2(str(_s), max_frags_out=191, return_masks=True)
                                _fi11 = _fcache191[_s]
                            _frags.append(_v11k.build_v11_frag_arrays(_fi11, max_atoms=96, max_frags=192))
                        _mf = max(max(f[4] for f in _frags), 1)
                        _mr = _ig_torch.zeros((_K, _mf, 96), dtype=_ig_torch.float32, device=_dev)
                        _fm = _ig_torch.zeros((_K, _mf), dtype=_ig_torch.float32, device=_dev)
                        _fc = _ig_torch.zeros((_K, _mf), dtype=_ig_torch.float32, device=_dev)
                        _fd = _ig_torch.zeros((_K, _mf), dtype=_ig_torch.uint8, device=_dev)
                        _fv = _ig_torch.zeros((_K, _mf), dtype=_ig_torch.bool, device=_dev)
                        for _ci, (_a, _b, _c, _d, _fn) in enumerate(_frags):
                            if _fn > 0:
                                _mr[_ci, :_fn] = _ig_torch.from_numpy(_a).to(_dev)
                                _fm[_ci, :_fn] = _ig_torch.from_numpy(_b).to(_dev)
                                _fc[_ci, :_fn] = _ig_torch.from_numpy(_c).to(_dev)
                                _fd[_ci, :_fn] = _ig_torch.from_numpy(_d).to(_dev)
                                _fv[_ci, :_fn] = True
                        with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                            _lg11, _, _ = _v11net.forward_slates(_sb, _gb, _mr, _fm, _fc, _fd, _fv, K=_K, edge_drop=0.0)
                        _sc11 = _lg11[0].float().cpu().numpy()
                        _acc = _v11_sum.setdefault(_mid, {})
                        _wcc = _v11_wsum.setdefault(_mid, {})
                        for _i, _s in enumerate(_cs):
                            if _vg[_i] and _ig_math.isfinite(float(_sc11[_i])):
                                _acc[_s] = _acc.get(_s, 0.0) + float(_v11_w) * float(_sc11[_i])
                                _wcc[_s] = _wcc.get(_s, 0.0) + float(_v11_w)
                            elif _s not in _acc:
                                _acc[_s] = 0.0; _wcc[_s] = 0.0
                del _v11net, _v11ck
                if _dev == 'cuda': _ig_torch.cuda.empty_cache()
            _v11_out = {m: {s: (d[s] / _v11_wsum[m][s] if _v11_wsum[m][s] > 0.0 else None) for s in d} for m, d in _v11_sum.items()}
            _audit['n_v11_scored'] = len(_v11_out)

        except Exception as _channel_error:
            raise RuntimeError('Q1 channel v11 failed') from _channel_error
        finally:
            _audit['dt_v11']=round(_ig_time.monotonic()-_q1_tick,3)
        from rdkit.Chem.MolStandardize import rdMolStandardize
        _swap_taut=rdMolStandardize.TautomerEnumerator()
        @_ig_lru(maxsize=None)
        def _swap_key(smiles):
            m=_ig_Chem.MolFromSmiles(smiles)
            return _ig_Chem.MolToInchiKey(_swap_taut.Canonicalize(m))[:14] or None if m is not None else None
        _fc_cands_by_mid=_all_cands_by_mid
        _fms_by_mid={m:[_identify(sm)[1] for sm in row[:25]] for m,row in _top25_by_mid.items()}
        _ice_cands_by_mid={m:cs for m,row in _top25_by_mid.items()
                            if (cs:=_ice_fuse.ice_candidates(row,_fms_by_mid[m],top_n=25))}
        # 5. Run ICEBERG 2.1 + GLACIER (exact H1N1 proxy policy) on same-formula groups of Spectral-FC order
        _ice_out, _gl_out = {}, {}
        if _ice_cands_by_mid:
            _left_now = (8.25 * 3600.0 - (_ig_time.time() - float(_nb_t0)) - 300.0) if isinstance(_nb_t0, (int, float)) else 3600.0
            _bgt = min(1500.0, max(120.0, (_left_now - 360.0) * 0.45)) if _is_rerun else 240.0
            _site_dir = str(_root / 'ice_site')
            _items = _ice_fuse.build_ice_input(_test_df, _ice_cands_by_mid, covered_only=True)
            _items_all = _ice_fuse.build_ice_input(_test_df, _ice_cands_by_mid, covered_only=False)
            _gl_items, _audit['gl_h1n1'] = _fw_gl_items_h1n1(_items, _items_all)
            with _ig_TD(prefix='ice-sparse-',dir=str(_root)) as _istage, _ig_TD(prefix='gl-sparse-',dir=str(_root)) as _gstage:
                _xargs=_v9_stage_ice_pkg(_ice_pkg,_istage,str(_assets))
                _igp,_ggp=_ig_Path(_istage),_ig_Path(_gstage)
                _q3_replace_runner(_igp,_ig_Path(_ice_pkg),'ice_runner.py')
                for _entry in _ig_Path(_gl_pkg).iterdir():
                    if _entry.name!='gl_runner.py':
                        (_ggp/_entry.name).symlink_to(_entry,target_is_directory=_entry.is_dir())
                _q3_replace_runner(_ggp,_ig_Path(_gl_pkg),'gl_runner.py')
                _ice_out=_q1_timed('ice',_ice_fuse.run_ice,_istage,_items,workdir=str(_root/'ice_work'),device=_dev,budget_s=_bgt,site=_site_dir,extra_args=_xargs)
                _gl_out=_q1_timed('gl',_gl_fuse.run_gl,_gstage,_gl_items,workdir=str(_root/'gl_work'),device=_dev,budget_s=_bgt,site=_site_dir,wheels=str(_igp/'wheels'),extra_args=_xargs)
            _audit['n_ice_scored'] = sum(1 for v in _ice_out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))
            _audit['n_gl_scored'] = sum(1 for v in _gl_out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))

        # 6. STRICT sum_lam = 1.00 5-Paradigm Same-Formula Fusion (reusing cached V10, V9, CP!)
        _fiora_q2={}
        _q2_meta={q:('/'.join(sorted({str(r.ionization_mode).lower() for r in rows})),) for q,rows in _qrows.items()}
        if MSAGG_WEIGHTS:
            from _fiora_neg_driver import run_scores
            _req={q:cs for q,cs in _top25_by_mid.items() if _direct_lib_sim.get(q,1.)<MSAGG_SHIELD}
            _fx=run_scores(_req,_test_pq,'q2_vote')
            _fiora_q2={q:dict(zip(_req[q],values,strict=True)) for q,values in _fx.items()}
        _new_preds = []
        for _row in _sub_orig.itertuples(index=False):
            _mid = str(_row.molecule_id)
            _cands = _fc_cands_by_mid.get(_mid, [])
            _sep = _seps_by_mid.get(_mid, ';')
            if len(_cands) < 2:
                _new_preds.append(_sep.join(_cands)); continue
            _top25 = _cands[:25]
            _fms = _fms_by_mid.get(_mid, [''] * len(_top25))
            _bscores = [1.0 / (i + 1) for i in range(len(_top25))]
            _id, _gd = _ice_out.get(_mid, {}), _gl_out.get(_mid, {})
            _v10d, _v9d, _cd, _v11d = _v10_out.get(_mid, {}), _v9_out.get(_mid, {}), _cp_out.get(_mid, {}), _v11_out.get(_mid, {})
            _has_i = any(v is not None for v in _id.values())
            _has_g = any(v is not None for v in _gd.values())
            _neural=(_v10d,_v9d,_cd,_v11d)
            if _mid in _lib_protected_mids or not all(any(v is not None and _ig_math.isfinite(v) for v in channel.values()) for channel in _neural):
                _new_preds.append(_sep.join(_cands))
                continue
            if _has_i and _has_g:
                _sdicts=[_id,_gd,*_neural]
                _lams=[.25,.25,.22,.10,.10,.08]
            elif _has_i or _has_g:
                _sdicts=[_id if _has_i else _gd,*_neural]
                _lams=[.34,.26,.14,.14,.12]
            else:
                _sdicts=list(_neural)
                _lams=[.48,.22,.16,.14]
            _audit['n_pos_fused' if any(str(r.ionization_mode).lower()=='positive' for r in _qrows.get(_mid,[])) else 'n_neg_fused']+=1
            # True-Benchmark Verified: FUSE_KEEP1 = True (lock Rank 1 unconditionally, fuse Ranks 2-25 with 6P!)
            if len(_top25) > 2:
                _rest = _top25[1:]
                _order = _gl_fuse.rerank_multi(_rest, None, [1.0 / (i + 2) for i in range(len(_rest))], _fms[1:], _sdicts, _lams, top_n=len(_rest), min_covered=2)
                _reord = [_top25[0]] + [_rest[i] for i in _order]
                assert _reord[0] == _top25[0]
            else:
                _reord = list(_top25)
            _channel_map=dict(zip(NEURAL,_neural))
            _channel_map.update(iceberg=_id,glacier=_gd,fiora=_fiora_q2.get(_mid,{}))
            _rows_q3=_qrows.get(_mid,[])
            _neg_only=bool(_rows_q3) and all(str(r.ionization_mode).lower()=='negative' for r in _rows_q3) and any(str(r.adduct)=='[M-H]-' for r in _rows_q3)
            _reord=_q3_stack(_reord,_channel_map,_direct_lib_sim.get(_mid),lambda sm:_identify(sm)[1] or None,
                             _swap_key,_neg_only,ENABLE_UNANIMOUS_SWAP,MSAGG_FORM_W)
            if _direct_lib_sim.get(_mid,1.)>=MSAGG_SHIELD and _reord[0]!=_top25[0]:
                raise RuntimeError('Q3 shield violation')
            assert len(_reord) == len(_top25) and sorted(_reord) == sorted(_top25)
            if _reord != _top25:
                _audit['n_5p_reranked'] += 1
                if _reord[0] != _top25[0]: _audit['n_5p_r1_moved'] += 1
            _new_preds.append(_sep.join(_reord + _cands[25:]))

        _out_df = _sub_orig.copy()
        _out_df[_col] = _new_preds
        assert len(_out_df) == len(_sub_orig) and (_out_df['molecule_id'].values == _sub_orig['molecule_id'].values).all()
        _audit['n_modified']=int((_out_df[_col]!=_sub_orig[_col]).sum())
        _audit['rank1_flips']=_audit['n_5p_r1_moved']
        print(f'Q3_MSAGG|shield={MSAGG_SHIELD}|alpha={MSAGG_ALPHA}|spec_form={MSAGG_FORM_W}|rank1_flips={_audit["rank1_flips"]}',flush=True)
        for _mid_c, _b2 in zip(_out_df['molecule_id'].astype(str), _out_df[_col]):
            _exp_cs = _fc_cands_by_mid.get(_mid_c, [])
            assert sorted(_exp_cs) == sorted(s for s in _ig_re.split('[; ]', _b2) if s)
        if not _is_rerun:
            assert _audit['n_v10_scored'] >= 1 and _audit['n_v9_scored'] >= 1 and _audit['n_cp_scored'] >= 1 and _audit['n_v11_scored'] >= 1
            if _ice_cands_by_mid:
                assert _audit['n_ice_scored'] >= 1 and _audit['n_gl_scored'] >= 1
        _ig_shutil.copyfile(_sub_path, _root / 'submission_pre_e160.csv')
        _tmp = _root / 'submission.e160_tmp.csv'
        _out_df.to_csv(_tmp, index=False)
        assert _ig_pd.read_csv(_tmp, dtype=str, keep_default_na=False).equals(_out_df)
        _ig_os.replace(_tmp, _sub_path)
        _audit['status'] = 'applied'
        _audit['elapsed_s'] = round(_ig_time.time() - _t0, 2)
    except Exception as _e:
        import traceback as _tb
        _tb.print_exc()
        _audit['status'] = f'error: {repr(_e)}'
        _audit['errors'] += 1
        if not _is_rerun:
            raise
    finally:
        _audit['dt_fiora']=globals().get('_q1_fiora_tail_s')
        _audit['dt_fiora_scope']='post-VT tail call'
        _audit['total_smoke_wall_s']=round(_ig_time.monotonic()-_q1_global_start,3)
        try:
            _audit['torch_peak_reserved_mib']=_ig_torch.cuda.max_memory_reserved()/2**20 if _ig_torch.cuda.is_initialized() else 0.
        except Exception as _telemetry_error:
            _audit['torch_peak_reserved_mib']=0.
            _audit['torch_vram_error']=repr(_telemetry_error)
        _audit['peak_vram_mb']=max(_q1_peak_vram,_audit['torch_peak_reserved_mib'])
        _audit['vram_scope']='max_per_device_sampled_and_local_allocator'
        open(str(_root / f'{_TAG}_audit.json'), 'w').write(_ig_json.dumps(_audit, indent=2))
        print(f'[{_TAG}]', _ig_json.dumps(_audit), flush=True)

_q4_selftest()
_run_e143()
