import csv, math, random, statistics as st
from collections import Counter, defaultdict

def read(path):
    with open(path,newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(path,rows):
    with open(path,'w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def num(s):
    v=float(s) if s else math.nan
    return v
def avg(xs):
    xs=[x for x in xs if math.isfinite(x)]
    return st.fmean(xs) if xs else math.nan
def quant(xs,p):
    i=p*(len(xs)-1); lo=int(i)
    return xs[lo]+(xs[math.ceil(i)]-xs[lo])*(i-lo)

a=read('work/exec148b-astra-out/casmi_query_audit.csv')
raw=read('work/exec150f-diag-v5/diag_ion_top2_cache.csv')
audit={(r['panel'],r['q']):r for r in a if r['blind']=='False'}
cache=defaultdict(dict)
for r in raw:
    k=(r['panel'],r['q'])
    assert r['model'] not in cache[k] and float(audit[k]['sim'])<.8
    cache[k][r['model']]=r
cohorts={'NP234':lambda r:r['panel']=='NP234','M76_disjoint':lambda r:r['cohort']=='M76_disjoint',
         'NP123_disjoint':lambda r:r['cohort']=='M76_disjoint' and r['natural_slice']=='True'}
groups={name:sorted(k for k,r in audit.items() if rule(r)) for name,rule in cohorts.items()}
for (name,ks),n,expected in zip(groups.items(),[234,101,75],[.925142,.664177,.808246]):
    base=st.fmean(float(audit[k]['proxy']) for k in ks)
    assert len(ks)==n and abs(base-expected)<1e-6
    print(name,n,sum(k in cache for k in ks),f'{base:.9f}')
print('CACHE',len(raw),dict(Counter(r['model'] for r in raw)),len(cache),'protected=0')
def values(k,col):
    return [num(r[col]) for r in cache.get(k,{}).values()]
def rr(k):return float(audit[k]['proxy'])
def data(k,model,col):return num(cache.get(k,{}).get(model,{}).get(col,''))
def shared(k,col):return next(iter(cache.get(k,{}).values()),{}).get(col,'')
signals={'ICE':lambda k:data(k,'ICEBERG','contrast'),'GL':lambda k:data(k,'GLACIER','contrast')}
signals.update({c:lambda k,key=key:avg(values(k,key)) for c,key in [('MEAN','contrast'),('BINARY','binary'),('SHIFT','shift'),('DONOR','donor')]})
for label,ks in [('NP234',groups['NP234']),('M76',groups['M76_disjoint']),('Combined',groups['NP234']+groups['M76_disjoint'])]:
    print('SEPARATION',label,end=' ')
    for name,f in signals.items():
        x=[f(k) for k in ks if rr(k)==.5 and math.isfinite(f(k))]
        y=[f(k) for k in ks if rr(k)==1 and math.isfinite(f(k))]
        auc=sum((u>v)+.5*(u==v) for u in x for v in y)/(len(x)*len(y)) if x and y else math.nan
        print(f'{name}:{len(x)}/{len(y)}:{avg(x):.4f}/{st.median(x) if x else math.nan:.4f}:{avg(y):.4f}/{st.median(y) if y else math.nan:.4f}:{auc:.4f}',end=' ')
    print()
arms=[]
for pref,ts in [('MEAN',[10,15,20,25]),('BOTH',[10,15]),('MSAGG_CONFIRM',[5,10,15]),('ICE_ONLY',[15]),('GL_ONLY',[15]),('BINARY',[15]),('BLIND',[15]),('DONOR',[15]),('SWAP_VETO',[15])]:
    for t in ts:arms.append((f'DIAG_{pref}'+(f'_T{t:02}' if pref!='SWAP_VETO' else ''),pref,t/100))
def fires(k,p,t,col='contrast'):
    models=cache.get(k,{})
    n=[v for v in values(k,'n_diag') if math.isfinite(v)]
    if not n or max(n)<2:return False
    scores=values(k,col)
    if p=='BOTH':return len(models)==2 and len(n)==2 and min(n)>=2 and all(x>0 for x in scores) and avg(scores)>=t
    if p.endswith('_ONLY'):
        m={'ICE_ONLY':'ICEBERG','GL_ONLY':'GLACIER'}[p]
        return data(k,m,'n_diag')>=2 and data(k,m,col)>=t
    if p=='MSAGG_CONFIRM' and not num(shared(k,'margin'))>0:return False
    if p=='SWAP_VETO' and shared(k,'proxy_swapped')!='True':return False
    return avg(scores)>=t
def delta(k,on):return (.5 if rr(k)==.5 else -.5 if rr(k)==1 else 0.) if on else 0.
score=[]
for name,ks in groups.items():
    rng=random.Random(12012)
    draws=[[rng.randrange(len(ks)) for _ in ks] for _ in range(5000)]
    base=st.fmean(map(rr,ks))
    for arm,p,t in arms:
        col={'BINARY':'binary','BLIND':'shift','DONOR':'donor'}.get(p,'contrast')
        on=[fires(k,p,t,col) for k in ks]
        ds=[delta(k,z) for k,z in zip(ks,on)]
        bs=[delta(k,fires(k,p,t,'shift')) for k in ks]
        s=sum(ds)
        boot=sorted(sum(ds[i] for i in d)/len(ks) for d in draws)
        wins=ds.count(.5); losses=ds.count(-.5)
        score.append(dict(cohort=name,n=len(ks),arm=arm,proxy=base,MRR=base+s/len(ks),delta=s/len(ks),
            lo=quant(boot,.025),hi=quant(boot,.975),wins=wins,losses=losses,lost_first=losses,new_first=wins,
            drop_best=(s-max(0,max(ds)))/(len(ks)-1),blind_delta=st.fmean(bs),
            real_minus_blind=st.fmean(x-y for x,y in zip(ds,bs)),changed=sum(on)))
write('work/exec151-diag-scorecard.csv',score)
lookup={(r['cohort'],r['arm']):r for r in score}
real=[x for x in arms if x[1] not in ('BINARY','BLIND','DONOR')]
qualified=[x[0] for x in real if all((r:=lookup[c,x[0]])['delta']>max(0,lookup[c,'DIAG_BINARY_T15']['delta'],lookup[c,'DIAG_BLIND_T15']['delta']) and r['drop_best']>0 and r['real_minus_blind']>0 for c in groups)]
best=max((x for x in real if x[1]!='SWAP_VETO'),key=lambda x:sum(lookup[c,x[0]]['delta'] for c in ('NP234','M76_disjoint')))
rows=[]
for k in sorted(cache):
    outcome='Truth B' if rr(k)==.5 else 'False positive' if rr(k)==1 and fires(k,best[1],best[2]) else ''
    if outcome:
        rows.append(dict(panel=k[0],q=k[1],outcome=outcome,sim=audit[k]['sim'],ice=signals['ICE'](k),gl=signals['GL'](k),
                         n_ice=data(k,'ICEBERG','n_diag'),n_gl=data(k,'GLACIER','n_diag'),binary=signals['BINARY'](k),
                         blind=signals['SHIFT'](k),margin=shared(k,'margin')))
write('work/exec151-diag-rows.csv',rows)
for arm,_,_ in arms:
    cells=[]
    for c in groups:
        r=lookup[c,arm];cells.append(f"{r['MRR']:.6f} {r['delta']:+.6f}[{r['lo']:+.6f},{r['hi']:+.6f}] {r['wins']}/{r['losses']} {r['drop_best']:+.6f} {r['real_minus_blind']:+.6f}")
    print(arm,' | '.join(cells))
print('BEST',best[0],dict(Counter(x['outcome'] for x in rows)))
print('PROMOTE_DIAG_ION_SUB_Q8='+','.join(qualified) if qualified else 'DIAG_ION_HOLD_OR_DROP')

