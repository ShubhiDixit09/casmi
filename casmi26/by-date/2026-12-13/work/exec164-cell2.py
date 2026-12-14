from collections import defaultdict, Counter
from statistics import fmean, pstdev
from math import isfinite, sqrt
import numpy as np
import pandas as pd

NET = ('v10','v9','v7_crossphys','v11')
PHYS = ('iceberg','glacier','fiora')
W = (1.4194089951139746,1.3845015476919549,1.0781130700020551,0.,
     .2780866460267366,.4932556094739015,.3662709168436014)

def zmap(xs):
    v={s:t for s,t in xs.items() if t is not None and isfinite(t)}
    if len(v)<2: return {}
    m,d=fmean(v.values()),pstdev(v.values())
    return {s:(t-m)/d if d>1e-9 else 0. for s,t in v.items()}

def eligible(sim):
    return sim is not None and isfinite(sim) and sim<.80

def keep1(order,data,lib):
    if len(order)<3 or lib>=.825 or not all(data[c] for c in NET):
        return list(order)
    forward=tuple(c for c in PHYS[:2] if data[c])
    w=([.48,.22,.16,.14],[.34,.26,.14,.14,.12],[.25,.25,.22,.10,.10,.08])[len(forward)]
    tail=order[1:]
    ix=rerank_multi(tail,None,[1/(2+i) for i in range(len(tail))],
                    [formula(s) or '' for s in tail],[data[c] for c in forward+NET],
                    w,top_n=len(tail),min_covered=2)
    assert sorted(ix)==list(range(len(tail)))
    return [order[0]]+[tail[i] for i in ix]

def m76_delta(order,dense,sparse):
    a,b=zmap(dense),zmap(sparse)
    slots=[i for i,s in enumerate(order) if i and s in a and s in b]
    out=list(order)
    score=lambda i:1/(1+i)+.4*(b[order[i]]-a[order[i]])
    for k,j in zip(slots,sorted(slots,key=score,reverse=True)):out[k]=order[j]
    return out

def fuse(order,data,sim,neg,soft=False,swap=True,extra=()):
    # Frozen Q6 hypothesis. No fitting. Formula shrinkage is the only soft=True change.
    order=list(order)
    if not eligible(sim) or len(order)<2:return order
    zs={c:zmap({s:data[c].get(s) for s in order}) for c in NET+PHYS}
    total=sum(w for c,w in zip(NET+PHYS,W) if zs[c])
    if total<=0:return order
    v=zmap({s:sum(w*zs[c].get(s,0.) for c,w in zip(NET+PHYS,W))/total for s in order})
    prior=zmap({s:1/sqrt(26 if s in extra else i+1) for i,s in enumerate(order)})
    families=defaultdict(list)
    for i,s in enumerate(order):
        if formula(s):families[formula(s)].append(i)
    out=order.copy()
    score=lambda s:prior.get(s,0)+2*v.get(s,0)
    for ix in families.values():
        for i,s in zip(ix,sorted([order[j] for j in ix],key=score,reverse=True)):out[i]=s
    groups=defaultdict(list)
    for s in out:
        if formula(s) and s in v:groups[formula(s)].append(v[s])
    ev={f:(fmean(a)+max(a))/2 for f,a in groups.items()}
    if len(ev)>1 and pstdev(ev.values())>1e-9:
        mu,sd=fmean(ev.values()),pstdev(ev.values())
        if soft and len(ev)==2:sd=max(sd,.25)
        out=[s for i,s in sorted(enumerate(out),key=lambda p:-(1/(1+p[0])+.30*(ev.get(formula(p[1]),mu)-mu)/sd))]
    if not swap or sim>=.70:return out
    aux=tuple(c for c in PHYS[:2] if data[c])
    if neg and data['fiora']:aux=('fiora',)
    if len(aux)==1 and aux!=('fiora',):return out
    a=out[0]; opts=[]
    if not identity(a) or not formula(a):return out
    for i,b in enumerate(out[1:],1):
        if formula(b)!=formula(a) or identity(b) in (None,identity(a)):continue
        if any(a not in zs[c] or b not in zs[c] for c in NET+aux):continue
        margin=[zs[c][b]-zs[c][a] for c in NET+aux]
        if min(margin)>=.30:opts.append((min(margin),fmean(margin),-i))
    if not opts:return out
    i=-max(opts)[2]
    return [out[i]]+out[:i]+out[i+1:]

def both_polarities(out,data,sim,mixed):
    # Only compare the top two AFTER Q6. Positive predictors are correlated.
    if not mixed or not eligible(sim) or len(out)<2:return out
    a,b=out[:2]
    if not formula(a) or formula(b)!=formula(a) or not identity(a) or identity(b) in (None,identity(a)):return out
    for c in PHYS:
        z=zmap({s:data[c].get(s) for s in out})
        if a not in z or b not in z or z[b]-z[a]<.30:return out
    return [b,a]+out[2:]

def rr(out,key):
    return next((1/(i+1) for i,s in enumerate(out[:25]) if identity(s)==key),0.)

def compact(out):
    seen=set(); ans=[]
    for s in out:
        k=identity(s)
        if not k:raise ValueError('Invalid candidate. Check the metric version before deduplicating')
        if k not in seen:ans.append(s);seen.add(k)
    return ans

def family_pair(out,data,sim):
    # Restrict the removal of the rank prior to a robust same-formula 1 vs 2 disagreement.
    if not eligible(sim) or len(out)<2:return out
    a,b=out[:2]
    if not formula(a) or formula(a)!=formula(b) or not identity(a) or identity(b) in (identity(a),None):
        return out
    groups=[]
    for family in [('v10','v9'),('v7_crossphys',),PHYS]:
        vals=[]
        for c in family:
            z=zmap({s:data[c].get(s) for s in out})
            if a in z and b in z:vals.append((W[(NET+PHYS).index(c)],z[b]-z[a]))
        if not vals:return out
        groups.append(sum(w*d for w,d in vals)/sum(w for w,d in vals))
    # Each two-family mean must favor the challenger. The three groups can share biases.
    if min((sum(groups)-u)/2 for u in groups)>=.15:return [b,a]+out[2:]
    return out
