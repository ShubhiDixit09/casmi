
wheel=one('rdkit-2026.3.3-cp313-cp313-manylinux_2_28_x86_64.whl','rdkit-2026-3-3-wheel')
if hashlib.sha256(wheel.read_bytes()).hexdigest()!='9a21f96d92c434c32a4c0d1cc6ebde5f0e57ddbbf24cbfbfd085a3a80e1ceab3': raise ValueError('RDKit wheel checksum mismatch')
subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','-q',str(wheel)],check=True,timeout=90)
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors


import sys
from functools import lru_cache
from rdkit import Chem,rdBase
from rdkit.Chem import rdMolDescriptors
if rdBase.rdkitVersion!='2026.03.3':
    raise ValueError('Unexpected RDKit version')

MAX_QUERIES=None
MAX_CANDS_SMOKE=None
NLC_ON = True
NLC_W = 1.0
NLC_RANK1 = False
NLC_LEAD_MAX, NLC_CHAL_MIN, NLC_STRENGTH = 0.10, 0.70, 0.15
NLC_LIB_TAU = 0.90
NLC_MIN_LOSS, NLC_MIN_INT, NLC_MIN_DIAG = 75.0, 0.02, 0.05
NLC_TOL_DA, NLC_TOL_PPM = 0.004, 8.0
NLC_MAX_GROUPS = 12
NLC_CAP_S = 900.0
_NLC_VERSION = '1.0.0'

import glob, json, math, os, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd

_NLC_H = 1.00782503207
_NLC_O = 15.99491461956
_NLC_NH3, _NLC_HCOOH = 17.02654910, 46.00547930
_NLC_CROSS_RING = (120.04226, 90.03169)          # C4H8O4, C3H6O3 from a C-hexoside


def _nlc_array(x):
    if isinstance(x, str):
        try:
            x = json.loads(x)
        except ValueError:
            x = x.replace(',', ' ').strip('[]').split()
    return np.asarray(x, dtype=np.float64).reshape(-1)


def _nlc_side_mass(mol, start, cut, iso):
    """Monoisotopic mass (with hydrogens, anions neutralised) of the atoms reachable from `start` without passing `cut`."""
    seen, stack = {start}, [start]
    while stack:
        a = mol.GetAtomWithIdx(stack.pop())
        for n in a.GetNeighbors():
            j = n.GetIdx()
            if j != cut and j not in seen:
                seen.add(j); stack.append(j)
    mass = 0.0
    for j in seen:
        a = mol.GetAtomWithIdx(j)
        mass += iso(a.GetSymbol()) + _NLC_H * (a.GetTotalNumHs() + (1 if a.GetFormalCharge() < 0 else 0))
    return mass, frozenset(seen)


def _nlc_anomeric(mol, c, other):
    """Ring carbon (not aromatic) bonded inside its ring to a ring oxygen: a sugar's anomeric carbon or an acetal carbon."""
    if c.GetSymbol() != 'C' or c.GetIsAromatic() or not c.IsInRing():
        return False
    for n in c.GetNeighbors():
        if n.GetIdx() != other and n.GetSymbol() == 'O' and n.IsInRing():
            if mol.GetBondBetweenAtoms(c.GetIdx(), n.GetIdx()).IsInRing():
                return True
    return False


def _nlc_losses(smiles, cache={}):
    """Sorted array of the neutral losses the structure's labile groups can give (None when RDKit cannot read it)."""
    if smiles in cache:
        return cache[smiles]
    from rdkit import Chem
    out = None
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        pt = Chem.GetPeriodicTable()
        iso = lambda s: pt.GetMostCommonIsotopeMass(s)
        groups = []                                   # (loss masses, leaving atoms)
        for b in mol.GetBonds():
            if b.GetBondType() != Chem.BondType.SINGLE or b.IsInRing():
                continue
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            for o, x in ((a1, a2), (a2, a1)):
                if o.GetSymbol() == 'O' and o.GetDegree() == 2:
                    if _nlc_anomeric(mol, x, o.GetIdx()):
                        m, side = _nlc_side_mass(mol, x.GetIdx(), o.GetIdx(), iso)
                        groups.append(((m - _NLC_H,), side))                       # sugar as anhydro unit
                    elif x.GetSymbol() == 'C' and any(
                            nb.GetBondType() == Chem.BondType.DOUBLE and nb.GetOtherAtom(x).GetSymbol() == 'O'
                            for nb in x.GetBonds()):
                        m, side = _nlc_side_mass(mol, x.GetIdx(), o.GetIdx(), iso)
                        groups.append(((m - _NLC_H, m + _NLC_O + _NLC_H), side))   # acyl as ketene, or the free acid
                    elif x.GetSymbol() == 'S':
                        m, side = _nlc_side_mass(mol, x.GetIdx(), o.GetIdx(), iso)
                        groups.append(((m - _NLC_H,), side))                       # SO3
                    elif x.GetSymbol() == 'P':
                        m, side = _nlc_side_mass(mol, x.GetIdx(), o.GetIdx(), iso)
                        groups.append(((m - _NLC_H, m + _NLC_O + _NLC_H), side))   # HPO3 or H3PO4
                elif o.GetIsAromatic() and o.GetSymbol() == 'C' and _nlc_anomeric(mol, x, o.GetIdx()):
                    groups.append((_NLC_CROSS_RING, frozenset()))                  # C-glycoside: cross-ring cleavage
        groups = groups[:NLC_MAX_GROUPS]
        losses = [d for g, _ in groups for d in g]
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                if groups[i][1] and groups[j][1] and not (groups[i][1] & groups[j][1]):
                    losses.append(groups[i][0][0] + groups[j][0][0])
        out = np.unique(np.round(np.asarray(losses, dtype=np.float64), 5))
    cache[smiles] = out
    return out


def _nlc_spectra(sub):
    """Per spectrum: (tolerance, intensities, observed-loss variants per peak) for one molecule's rows of test.parquet."""
    specs = []
    for r in sub.itertuples():
        adduct = str(r.adduct)
        if adduct.endswith(('2+', '2-')):
            continue
        prec = float(r.precursor_mz)
        mz, it = _nlc_array(r.ms2_mzs), _nlc_array(r.ms2_normalized_intensities)
        if len(mz) != len(it) or not len(mz) or not np.isfinite(prec):
            continue
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        mz, it = mz[ok], it[ok]
        if not len(it):
            continue
        it = it / it.max()
        loss = prec - mz
        keep = (it >= NLC_MIN_INT) & (loss >= NLC_MIN_LOSS)
        if not keep.any():
            continue
        shifts = [0.0]
        if 'NH4' in adduct:
            shifts.append(_NLC_NH3)                   # ammonium adducts lose NH3 on the way
        if 'FA' in adduct or 'HCOO' in adduct:
            shifts.append(_NLC_HCOOH)                 # formate adducts lose HCOOH on the way
        variants = np.stack([loss[keep] - s for s in shifts], 1)
        specs.append((max(NLC_TOL_DA, NLC_TOL_PPM * 1e-6 * prec), it[keep], variants))
    return specs


def nlc_scores(specs, cands):
    """(score per candidate in [0, 1], strength) or (None, 0.0) when no spectrum has diagnostic losses."""
    losses = [_nlc_losses(s) for s in cands]
    per, strength = [], 0.0
    for tol, it, var in specs:
        ex = np.zeros((len(cands), len(it)), dtype=bool)
        for k, d in enumerate(losses):
            if d is not None and len(d):
                ex[k] = (np.abs(var[:, :, None] - d[None, None, :]) <= tol).any(axis=(1, 2))
        diag = ex.any(axis=0)
        total = float(it[diag].sum())
        if total < NLC_MIN_DIAG:
            continue
        strength = max(strength, total)
        per.append((ex[:, diag] * it[diag]).sum(axis=1) / total)
    if not per:
        return None, 0.0
    return np.mean(per, axis=0), strength


def _nlc_formula(s, cache={}):
    if s not in cache:
        from rdkit import Chem
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
        m = Chem.MolFromSmiles(s)
        cache[s] = CalcMolFormula(m) if m is not None else None
    return cache[s]


def nlc_rerank(L, score, strength, protect):
    """New list from list L and per-candidate scores; returns (list, rank-1 swapped)."""
    keys = [-math.log(i + 1) + NLC_W * float(score[i]) for i in range(len(L))]
    order = [0] + sorted(range(1, len(L)), key=lambda i: -keys[i])
    out, swapped = [L[i] for i in order], False
    if NLC_RANK1 and not protect and len(L) > 1 and strength >= NLC_STRENGTH and score[0] <= NLC_LEAD_MAX:
        f1 = _nlc_formula(L[0])
        for i in (1, 2):
            if i < len(L) and score[i] >= NLC_CHAL_MIN and f1 is not None and _nlc_formula(L[i]) == f1:
                rest = [x for x in out if x not in (L[0], L[i])]
                out, swapped = [L[i], L[0]] + rest, True
                break
    return out, swapped



from collections import Counter
import math,re
MASSES = dict(C=12.0, H=1.00782503223, N=14.00307400443, O=15.99491461957, S=31.9720711744, P=30.97376199842, F=18.99840316273, Cl=34.968852682, Br=78.9183376, I=126.9044719, Si=27.976926535)

def formula_mass(formula):
    parts = re.findall('([A-Z][a-z]?)(\\d*)', formula)
    if not parts or ''.join((a + b for a, b in parts)) != formula or any((a not in MASSES for a, b in parts)):
        return None
    return sum((MASSES[a] * int(b or 1) for a, b in parts))

def evidence_order(formulas, neutral):
    votes = Counter()
    for i, formula in enumerate(formulas[:10]):
        if formula:
            votes[formula] += 1 / math.sqrt(1 + i)
    total = sum(votes.values())
    scores = []
    for i, formula in enumerate(formulas):
        mass = formula_mass(formula)
        ppm = abs(mass - neutral) / neutral * 1e6 if neutral > 0 and mass else None
        fit = math.exp(-0.5 * (ppm / 5) ** 2) if ppm is not None else 0.5
        consensus = votes[formula] / total if total else 0.0
        scores.append(-math.log1p(i) + 1.35 * (0.75 * fit + 0.50 * consensus))
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    if order and order[0] > 3:
        order.remove(0)
        order.insert(0, 0)
    return order

from collections import Counter
import math
import numpy as np

def normalize(values):
    values = np.asarray(values, dtype=float)
    sd = float(values.std())
    return np.zeros_like(values) if sd < 1e-6 else np.clip((values-values.mean())/sd,-3.,3.)

def order_tail(candidates, scores, arm, direct, library, protected, analog):
    old = list(candidates)
    current = old.copy()
    covered = [c for c,s in scores.items() if len(s)==2 and all(math.isfinite(x) for x in s)]
    slots = [i for i in range(1,min(25,len(old))) if old[i] in covered]
    if len(slots)<3 or (arm.startswith('FACS') and (direct>=.80 or library>=.90)):
        return old
    a,b = np.asarray([scores[c] for c in covered],dtype=float).T
    facs = arm.startswith('FACS')
    a,b = normalize(a), normalize(b)
    consensus = .5*(a+b)-.10*np.abs(a-b)
    evidence = dict(zip(covered,zip(a,b,consensus)))
    position = {c:i for i,c in enumerate(old)}
    prior = {c:-math.log(i+1) for c,i in position.items()}
    if not facs:
        ranked = sorted((old[i] for i in slots),key=lambda c:-(prior[c]+.25*evidence[c][2]))
        for i,c in zip(slots,ranked):
            current[i]=c
        if max(abs(i-position[c]) for i,c in enumerate(current))>3:
            return old
        return current
    for _ in range(3):
        moved = False
        for i in range(1,min(25,len(current))-1):
            p,q = current[i:i+2]
            if p not in evidence or q not in evidence or (p,q) in protected:
                continue
            ap,bp,sp=evidence[p]
            aq,bq,sq=evidence[q]
            if not (aq>ap and bq>bp and sq>sp):
                continue
            pa,pb=analog.get(p,math.nan),analog.get(q,math.nan)
            delta=0.
            if arm=='FACS_ANALOG' and math.isfinite(pa) and math.isfinite(pb) and max(pa,pb)>=-1.:
                delta=float(np.clip(pb,-3,3)-np.clip(pa,-3,3))/3.
            if prior[q]-prior[p]+.20*(sq-sp)+.20*delta<=.015:
                continue
            if max(abs(i+1-position[p]),abs(i-position[q]))>3:
                continue
            current[i:i+2]=q,p
            moved=True
        if not moved:
            break
    return current



import lightgbm as lgb
from catboost import CatBoostRanker
from sklearn.model_selection import GroupKFold
sys.path.insert(0,str(bundle))
from stage2_live_features import transform,ELEMENTS
from functools import lru_cache
from collections import Counter

@lru_cache(maxsize=None)
def molecule(smiles):
    m=Chem.MolFromSmiles(smiles)
    if m is None: return None,''
    counts=Counter(a.GetSymbol() for a in Chem.AddHs(m).GetAtoms())
    formula=tuple(counts[e] for e in ELEMENTS) if not counts.keys()-set(ELEMENTS) else None
    return formula,rdMolDescriptors.CalcMolFormula(m)

d=f.sort_values(['query_id','base_rank'],kind='stable').reset_index(drop=True)
d['formula']=d.smiles.map(lambda s:molecule(s)[0])
# Reproduce M63 fold assignment on the full candidate table. Each query uses
# only its held-out models. Recompute features on the actual top-25 pool.
fold_for={}
for i,(_,val) in enumerate(GroupKFold(5).split(d,groups=d.truth)):
    for q in d.query_id.iloc[val].unique():
        if q in fold_for: raise ValueError(f'Query assigned to multiple folds: {q}')
        fold_for[q]=i
models=[(lgb.Booster(model_file=str(bundle/f'lgb_f{i}.txt')),CatBoostRanker().load_model(str(bundle/f'cat_f{i}.cbm'))) for i in range(5)]

def z(v):
    v=np.asarray(v,dtype=float)
    return (v-v.mean())/max(float(v.std()),1e-8)

def h1(h,prefix,w,dual,threshold,locked_weight=None):
    s=h.iloc[0]
    if not dual and bool(s.has_negative_spectrum): return h
    lock=float(s[prefix+'direct_lib_sim'])>=threshold
    weight=locked_weight if lock and locked_weight is not None else w
    order=np.arange(len(h))
    for _,g in h.groupby('formula',dropna=True,sort=False):
        ids=g.index.to_numpy()
        if lock: ids=ids[ids!=0]
        cols=[prefix+'ice_cos',prefix+'glacier_cos']
        ids=ids[np.isfinite(h.loc[ids,cols]).all(axis=1).to_numpy()]
        if len(ids)<2:continue
        a,b=h.loc[ids,cols].to_numpy().T
        score=1/(ids+1)+weight*.5*(z(a)+z(b))
        order[ids]=ids[np.argsort(-score,kind='stable')]
    return h.iloc[order].reset_index(drop=True)

def fiora(h,prefix):
    if float(h.fragment_sign.iloc[0])>=0:return h
    scores=h[prefix+'fiora_cos'].to_numpy()[1:]
    ix=np.flatnonzero(np.isfinite(scores))+1
    if len(ix)<2:return h
    order=np.arange(len(h))
    order[ix]=ix[np.argsort(-(-1.5*np.log(ix+1)+.40*z(scores[ix-1])),kind='stable')]
    return h.iloc[order].reset_index(drop=True)

def clean(h,prefix):
    s=h.iloc[0]; blind=bool(prefix)
    mass=float(s.blind_donor_mass if blind else s.neutral_mass)
    sign=1 if s.fragment_sign>0 else -1
    prec=mass+sign*1.007276 if blind else float(s.precursor_mz)
    spec=pd.DataFrame([dict(adduct='[M+H]+' if sign>0 else '[M-H]-',precursor_mz=prec,ms2_mzs=s[prefix+'mz'],ms2_normalized_intensities=s[prefix+'intensity'])])
    if float(s[prefix+'direct_lib_sim'])<.90:
        smiles=h.smiles.tolist()
        scores,strength=nlc_scores(_nlc_spectra(spec),smiles)
        if scores is not None:
            ordered,_=nlc_rerank(smiles,scores,strength,protect=True)
            h=h.iloc[[smiles.index(x) for x in ordered]].reset_index(drop=True)
    order=evidence_order([molecule(sm)[1] for sm in h.smiles],mass)
    return h.iloc[order].reset_index(drop=True)

def sdr(h,prefix):
    keys=h.key.tolist()
    scores=dict(zip(keys,zip(h[prefix+'base_neural'],h[prefix+'v3'])))
    ordered=order_tail(keys,scores,'SDR',0.,0.,set(),{})
    return h.iloc[[keys.index(k) for k in ordered]].reset_index(drop=True)

def s2(h,prefix,q):
    a,b=models[fold_for[q]]
    x=transform(h,blind=bool(prefix))
    scores=.5*(pd.Series(a.predict(x)).rank(pct=True).to_numpy()+pd.Series(b.predict(x)).rank(pct=True).to_numpy())
    if not np.isfinite(scores).all():raise ValueError(f'Nonfinite S2 scores for {q}')
    if float(h[prefix+'direct_lib_sim'].iloc[0])>=.90:
        scores[0]=np.inf
    return h.iloc[np.argsort(-scores,kind='stable')]

names=['Base','M1_chained','N1_chained','S2_chained']
results={}
for q,g in d.groupby('query_id',sort=False):
    views=[]
    for blind in (False,True):
        if blind and q not in paired:break
        prefix='blind_' if blind else ''
        h=(g.sort_values('blind_base_neural',ascending=False,kind='stable') if blind else g).head(25).reset_index(drop=True)
        m=fiora(h1(h,prefix,.25,False,.80,.20),prefix)
        nn=sdr(fiora(h1(clean(h,prefix),prefix,1.,True,.90),prefix),prefix)
        ss=s2(nn,prefix,q)
        truth=h.truth.iloc[0]
        views.append([next((1/(i+1) for i,k in enumerate(t.key) if k==truth),0.) for t in (h,m,nn,ss)])
    results[q]=views
rng=np.random.default_rng(64)
for cohort,ids in [('ALL_338',COHORT_KEYS),('NP_238',NP_KEYS),('NON_NP_100',sorted(set(COHORT_KEYS)-set(NP_KEYS)))]:
    ids=sorted(ids)
    real=np.asarray([results[q][0] if q in results else [0.]*4 for q in ids])
    bp=[q for q in ids if q in paired]
    br=np.asarray([results[q][0] for q in bp])
    bl=np.asarray([results[q][1] for q in bp])
    draws=rng.integers(len(ids),size=(1000,len(ids)))
    for i in range(1,4):
        delta=real[:,i]-real[:,0]; prev=real[:,i]-real[:,i-1]
        lo,hi=np.quantile(delta[draws].mean(1),[.025,.975])
        plo,phi=np.quantile(prev[draws].mean(1),[.025,.975])
        print(f'M64_CHAIN|cohort={cohort}|arm={names[i]}|n={len(ids)}|base_mrr25={real[:,0].mean():.6f}|mrr25={real[:,i].mean():.6f}|blind_n={len(bp)}|blind_mrr25={bl[:,i].mean():.6f}|delta_spec={(br[:,i]-bl[:,i]).mean():.6f}|rescues={(delta>0).sum()}|damages={(delta<0).sum()}|boot95_lo={lo:.6f}|boot95_hi={hi:.6f}|prev={names[i-1]}|prev_delta={prev.mean():.6f}|prev_lo={plo:.6f}|prev_hi={phi:.6f}',flush=True)

