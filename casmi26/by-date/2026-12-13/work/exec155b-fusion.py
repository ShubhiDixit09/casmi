from math import sqrt, isfinite
from statistics import fmean, pstdev
from collections import defaultdict

def zscore(xs):
    spread=pstdev(xs) if len(xs)>1 else 0.
    center=fmean(xs) if xs else 0.
    return [(v-center)/spread if spread>1e-9 else 0. for v in xs]

def locked(order,head):
    return ([head]+[s for s in order if s!=head]) if head is not None else order

def fuse_rank(order, channels, formula, added=(), head=None):
    if len(order)<2:return list(order)
    prior=zscore([1/sqrt(26 if s in added else i+1) for i,s in enumerate(order)])
    evidence=[0.]*len(order)
    for values,weight in zip(channels,(1.419409,1.384502,1.078113)):
        covered=[(i,values[s]) for i,s in enumerate(order) if values.get(s) is not None and isfinite(values[s])]
        for (i,_),v in zip(covered,zscore([v for _,v in covered])):evidence[i]+=weight*v
    ev=zscore(evidence)
    slots=defaultdict(list)
    for i,s in enumerate(order):
        if formula(s):slots[formula(s)].append(i)
    out=list(range(len(order)))
    for indices in slots.values():
        for i,j in zip(indices,sorted(indices,key=lambda j:-(prior[j]+2*ev[j]))):out[i]=j
    grouped={f:[ev[i] for i in ix] for f,ix in slots.items()}
    names=list(grouped)
    fs=dict(zip(names,zscore([(fmean(grouped[f])+max(grouped[f]))/2 for f in names])))
    result=[order[j] for i,j in sorted(enumerate(out),key=lambda p:-(1/(1+p[0])+.30*fs.get(formula(order[p[1]]),0.)))]
    return locked(result,head)

def ordered_reserve(anchor,extras):
    return list(dict.fromkeys([*anchor[:20],*extras[:3],*anchor[20:]]))[:25]

def lock_fixture():
    assert locked(['B','C','A'],'A')==['A','B','C']
    assert ordered_reserve(list(range(25)),[30,31,32,33])==list(range(20))+[30,31,32,20,21]
    assert fuse_rank(['a','b'],[{'a':0.,'b':1.}]*3,lambda _: 'f',head='a')[0]=='a'
lock_fixture()
