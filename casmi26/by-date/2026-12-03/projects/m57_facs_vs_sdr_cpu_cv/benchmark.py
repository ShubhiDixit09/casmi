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

def assess(r, arm, blind=False):
    view=r['blind'] if blind else r['real']
    before=view['candidates']
    protected=set(map(tuple,view['protected_forward_pairs']))
    scores=view['scores']
    after=order_tail(before,scores,arm,float(view['direct_lib_sim']),float(view['library_sim']),
                     protected,view.get('analog',{}))
    if before[:1]!=after[:1] or Counter(before)!=Counter(after) or before[25:]!=after[25:]:
        raise ValueError(f'Rank or membership invariant failed for {r["query_id"]}')
    def rank(xs):
        return xs.index(r['truth'])+1 if r['truth'] in xs else math.inf
    a,b=rank(before),rank(after)
    rr=lambda k: 1/k if k<=25 else 0.
    return rr(a),rr(b),int(2<=b<=5)-int(2<=a<=5)

def evaluate(rows, receipt):
    hold, np_keys=set(HOLDOUT),set(NP_KEYS)
    keys={r['query_id'] for r in rows}
    if len(rows)!=338 or keys!=set(COHORT_KEYS) or len(keys & np_keys)!=238:
        raise ValueError('Exact 338/238 fixed cohort mismatch')
    models=receipt['models']
    if set(models)!={'fold0','simnp_v3'} or not models['simnp_v3']['checkpoint_sha256'].startswith('4e77c66a'):
        raise ValueError('Expected Fold0 and pinned SimNP v3 scoring provenance')
    for model, info in models.items():
        if not info['train_keys'] or set(info['train_keys'])&hold:
            raise ValueError(f'Held-out identity exposure for {model}')
    if not receipt['retrieval_library_keys'] or set(receipt['retrieval_library_keys'])&hold:
        raise ValueError('Retrieval library overlaps holdout or lacks keys')
    for r in rows:
        if not r['blind']:
            continue
        b=r['blind']
        if b['donor_key'] in hold or b['adduct']!=r['real']['adduct'] or abs(b['precursor_mz']/r['real']['precursor_mz']-1)>10e-6:
            raise ValueError(f'Invalid matched-mass blind donor for {r["query_id"]}')
    arms=['FACS_NEURAL','SDR']
    if receipt.get('analog_holdout_predictions_verified') is True:
        if not receipt['analog_train_keys'] or set(receipt['analog_train_keys'])&hold:
            raise ValueError('Analog holdout contamination or absent training receipt')
        arms.append('FACS_ANALOG')
    rng=np.random.default_rng(57)
    for label, cohort in [('ALL_UNSEEN',rows),('NP_VT15',[r for r in rows if r['query_id'] in np_keys])]:
        take=rng.integers(len(cohort),size=(1000,len(cohort)))
        for arm in arms:
            base,out,tail=np.asarray([assess(r,arm) for r in cohort]).T
            blind=[assess(r,arm,True) for r in cohort if r['blind']]
            if not blind:
                raise ValueError(f'No matched blind controls for {label}')
            b0,b1,_=np.asarray(blind).T
            diff=out-base
            lo,hi=np.quantile(diff[take].mean(1),[.025,.975])
            print(f'M57_TAIL|cohort={label}|arm={arm}|n={len(cohort)}|base_mrr25={base.mean():.6f}'
                  f'|mrr25={out.mean():.6f}|ranks2_5_delta={tail.mean():.6f}|rescues={(diff>0).sum()}'
                  f'|damages={(diff<0).sum()}|rank1_changed=0|blind_n={len(blind)}|blind_base={b0.mean():.6f}'
                  f'|blind_mrr25={b1.mean():.6f}|boot95_lo={lo:.6f}|boot95_hi={hi:.6f}',flush=True)

evaluate(json.loads(payload.read_text()), manifest)
