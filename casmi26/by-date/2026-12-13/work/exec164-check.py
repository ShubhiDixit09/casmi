from pathlib import Path
import sys, subprocess, hashlib, signal
def stop_deadline(*args):
    raise TimeoutError('EXTLIB 30-minute hard deadline')
signal.signal(signal.SIGALRM,stop_deadline)
signal.alarm(1800)
root=Path('/kaggle/input')
abi=f'cp{sys.version_info.major}{sys.version_info.minor}'
wheel,=[p for p in root.rglob(f'rdkit-2026.3.3-{abi}-{abi}-*x86_64.whl') if 'rdkit-2026-3-3-wheel' in p.parts and 'dmitriigluzdov' not in p.parts]
subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps',str(wheel)],check=True)
from rdkit import rdBase
assert rdBase.rdkitVersion=='2026.03.3'
import json
def one(file,slug):
    paths=[p for p in root.rglob(file) if slug in p.parts]
    if len(paths)!=1:raise ValueError((file,slug,paths))
    return paths[0]
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

from functools import lru_cache
root=Path('/kaggle/input')

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
path=one('gl_fuse.py','casmi26-attributed-v4g-reproduction-assets')
entry=json.loads((path.parent/'MANIFEST.json').read_text())['files']['gl_fuse.py']
assert digest(path)==(entry['sha256'] if isinstance(entry,dict) else entry)
sys.path.insert(0,str(path.parent))
import gl_fuse
assert Path(gl_fuse.__file__).resolve()==path.resolve()
rerank_multi=gl_fuse.rerank_multi
taut=rdMolStandardize.TautomerEnumerator()
@lru_cache(None)
def identity(s):
    m=Chem.MolFromSmiles(s)
    return (Chem.MolToInchiKey(taut.Canonicalize(m))[:14] or None) if m is not None else None
@lru_cache(None)
def formula(s):
    m=Chem.MolFromSmiles(s)
    return rdMolDescriptors.CalcMolFormula(m) if m is not None else None
print('RDKit',rdBase.rdkitVersion,'gl_fuse',digest(path))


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


np_slug='casmi26-np234-timstof-cache-gpu'
specs=[
 ('NP234',np_slug,np_slug,'np234_timstof_raw_scores.parquet',234,114943,
  'a1e246787f558fa4c34dfd3d358cd880c1225b588629393eb219c52792605052'),
 ('M76','casmi26-m76-live-k0-150-v3','casmi26-m76-q2-clean-ablation-gpu',
  'm76_q2_raw_scores.parquet',150,65039,
  '50cc5569e9b304d4863f1286d424b8c4e0d234bc99967bd95e736392b77fd959')]
def data_maps(raw):
    neural=defaultdict(dict); physics=defaultdict(list); rich=set()
    for r in raw.itertuples(index=False):
        if r.view not in ('all','spectrum') or pd.isna(r.native) or not isfinite(r.native):continue
        k=(str(r.query_id),bool(r.blind),r.channel)
        if r.view=='all' and r.channel in NET:
            neural[k][r.smiles]=float(r.native)
        elif r.view=='spectrum' and r.channel in PHYS:
            strong=r.n_peaks_strong>=5
            if strong:rich.add(k)
            physics[k,r.smiles].append((float(r.native),strong))
    sparse=defaultdict(dict); dense=defaultdict(dict)
    for (k,s),vals in physics.items():
        w=[1. if strong or k not in rich else .25 for u,strong in vals]
        sparse[k][s]=sum(t*u for t,(u,_) in zip(w,vals))/sum(w)
        dense[k][s]=fmean(u for u,_ in vals)
    def produce(q,b,order):
        d={c:{s:x for s,x in (neural if c in NET else sparse)[q,b,c].items() if s in order} for c in NET+PHYS}
        return d,{s:x for s,x in dense[q,b,'fiora'].items() if s in order}
    return produce

STATE={}
ORIGINAL_K2={}
LIB_GATE={}

def replay(tag,slug,rslug,filename,n,nr,sha):
    cache=one('ground_truth.parquet',slug).parent
    path=one(filename,rslug)
    h=digest(path); print(tag,'raw cache',h)
    if h!=sha:raise ValueError('Raw score SHA differs from tracker. Check mount versions.')
    raw=pd.read_parquet(path)
    assert len(raw)==nr
    make=data_maps(raw)
    def read(which):
        f=pd.read_csv(cache/(which+'_submission.csv'),dtype=str,keep_default_na=False)
        return f.set_index('molecule_id',verify_integrity=True).smiles.map(lambda s:s.split(';')[:25]).to_dict()
    m1,k2=read('m1'),read('k2')
    gt=pd.read_parquet(cache/'ground_truth.parquet').set_index('query_id',verify_integrity=True)
    keys={str(q):identity(sm) for q,sm in gt.true_smiles.items()}
    assert len(keys)==len(set(keys.values()))==n and None not in keys and set(m1)==set(k2)==set(keys)
    direct=json.loads((cache/'direct_lib_sim.json').read_text())
    ev=pd.read_parquet(cache/'pre_vt_state/frozen_candidate_evidence.parquet',columns=['molecule_id','library_max'])
    lib=ev.groupby('molecule_id').library_max.max().to_dict()
    obs=pd.read_parquet(cache/'test.parquet')
    pairs=set(raw.loc[raw.blind.eq(True),'query_id'].astype(str))
    assert len(pairs)==(107 if tag=='NP234' else 64)
    counts=Counter(); results=[]
    for q,g in obs.groupby('molecule_id'):
        q=str(q); pol=set(g.ionization_mode.astype(str).str.lower())
        has_pos=g.adduct.astype(str).str.endswith('+').any()
        neg=pol=={'negative'}; mixed=pol=={'positive','negative'}
        sim=direct.get(q); lm=lib.get(q,0.)
        if Counter(m1[q])!=Counter(k2[q]):raise ValueError(f'Pool changed at {q}. Rescore missing candidates first.')
        counts['order_diff']+=m1[q]!=k2[q]; counts['head_diff']+=identity(m1[q][0])!=identity(k2[q][0])
        for b in ([False,True] if q in pairs else [False]):
            all_scores,dense=make(q,b,m1[q])
            h=keep1(m1[q],all_scores,lm)
            if tag=='M76' and eligible(sim):h=m76_delta(h,dense,all_scores['fiora'])
            hist=fuse(h,all_scores,sim,neg)
            # Isolate input order, M76 delta and channel availability, in this order.
            start=keep1(k2[q],all_scores,lm)
            h2=m76_delta(start,dense,all_scores['fiora']) if tag=='M76' and eligible(sim) else start
            k2only=fuse(h2,all_scores,sim,neg)
            nodouble=fuse(start,all_scores,sim,neg)
            masked={**all_scores,'fiora':{} if has_pos else all_scores['fiora']}
            masked_rank=fuse(start,masked,sim,neg)
            active=eligible(sim) and lm<.825 and all(masked[c] for c in NET)
            # Legacy KEEP1 can still change the protected tail in the archive.
            ref=masked_rank if active else (start if sim is not None and isfinite(sim) and sim>=.80 else k2[q])
            ORIGINAL_K2[tag,q,b]=k2[q]
            LIB_GATE[tag,q,b]=lm
            STATE[tag,q,b]=(start,ref,masked,sim,neg,keys[q],active)
            arms={'history':hist,'K2_input':k2only,'remove_delta':nodouble,
                  'mask_mixed':masked_rank,'proxy':ref,'compact':compact(ref)}
            arms['single_pass']=fuse(k2[q],masked,sim,neg) if active else ref
            arms['two_formula']=fuse(start,masked,sim,neg,soft=True) if active else ref
            arms['mixed_all']=nodouble if active and mixed else ref
            arms['mixed_pair']=both_polarities(ref,all_scores,sim,mixed) if active else ref
            arms['family_pair']=family_pair(ref,masked,sim) if active else ref
            if not b:
                counts['mixed_FIORA_available']+=bool(mixed and all_scores['fiora'])
                counts['mixed_FIORA_eligible']+=bool(mixed and all_scores['fiora'] and active)
                counts['two_formula_eligible']+=bool(active and len(set(map(formula,start)))==2)
                counts['dup_rows']+=len(ref)!=len(arms['compact'])
            rec=dict(panel=tag,q=q,key=keys[q],blind=b,polarity='/'.join(sorted(pol)),sim=sim,
                     spectra=len(g),instrument='/'.join(sorted(set(g.instrument_type.astype(str)))),
                     k2_m1_changed=m1[q]!=k2[q],fiora=bool(all_scores['fiora']),active=active,
                     duplicate_slots=len(ref)-len(arms['compact']))
            for arm,x in arms.items():
                if arm!='compact':assert Counter(x)==Counter(ref)
                rec[arm]=rr(x,keys[q]);rec[arm+'_head']=identity(x[0])
                rec[arm+'_order']=' '.join(map(identity,x))
            assert rec['compact']>=rec['proxy']
            for arm in ('single_pass','two_formula','mixed_all','mixed_pair','family_pair'):
                if not eligible(sim):assert arms[arm]==ref
            results.append(rec)
    print(tag,dict(counts))
    return pd.DataFrame(results)

df=pd.concat([replay(*args) for args in specs],ignore_index=True)
assert not df.duplicated(['panel','key','blind']).any()
npkeys=set(df[df.panel=='NP234'].key)
df['cohort']=np.where(df.panel=='NP234','NP234',np.where(df.key.isin(npkeys),'overlap','M76_disjoint'))
real=df[~df.blind]
assert len(real)==384 and (real.cohort=='overlap').sum()==49
# Optional exact natural-product slice, using the archive's key definitions.
# No fallback to guessing membership when the products are absent.
df['natural_slice']=False
def natural_subsets():
    p=one('ground_truth.parquet',specs[1][1]).parent/'train.parquet'
    if not p.is_file():return
    labs=pd.read_parquet(p,columns=['inchikey14','ingest_lib'])
    natural=set(labs.loc[labs.ingest_lib=='enveda-np-examples','inchikey14'])
    for p in root.rglob('pool_meta.parquet'):
        tab=pd.read_parquet(p,columns=['key','src'])
        natural.update(tab.loc[tab.src>=2,'key'])
    for p in root.rglob('natural_products.parquet'):
        tab=pd.read_parquet(p)
        for col in ('ik14','scorer_key'):
            if col in tab:natural.update(tab[col].dropna())
    sel=(df.panel=='M76')&df.key.isin(natural)
    t=df[sel&~df.blind];d=t[t.cohort=='M76_disjoint']
    if (len(t),len(d))!=(123,75) or abs(t.history.mean()-.778172704)>1e-7 or abs(d.history.mean()-.803877493)>1e-7:
        print('NP123 membership or parity unresolved. Omit optional NP slices.',len(t),len(d))
        return
    df.loc[sel,'natural_slice']=True
try:
    natural_subsets()
except (ValueError,OSError,KeyError) as err:
    print('Optional NP123 inputs unavailable',str(err)[:300])
print('M76 natural rows verified by counts and aggregate checks',int((df.natural_slice&~df.blind).sum()))

df.to_csv('casmi_query_audit.csv',index=False)
parity=True
for name,subset,expected in [('NP234',real[real.panel=='NP234'],.922845803),
                             ('M76',real[real.panel=='M76'],.702331247),
                             ('M76_disjoint',real[real.cohort=='M76_disjoint'],.682428281)]:
    v=subset.history.mean()
    print('Historical replay',name,len(subset),round(v,9),'expected',expected)
    parity &= abs(v-expected)<1e-7
if not parity:raise ValueError('Historical aggregate mismatch. Inspect query audit and V13 source before interpreting any arms.')


import csv
import math
import re
import pyarrow.parquet as pq

def cosine(a,b):
    import bisect
    am, ai = a
    bm, bi = b
    edges=[]
    for i,m in enumerate(am):
        tol=max(.02,m*20e-6)
        for j in range(bisect.bisect_left(bm,m-tol),bisect.bisect_right(bm,m+tol)):
            edges.append((ai[i]*bi[j],i,j))
    used_a=set()
    used_b=set()
    total=0.
    for w,i,j in sorted(edges,reverse=True):
        if i not in used_a and j not in used_b:
            total+=w
            used_a.add(i)
            used_b.add(j)
    return min(1.,total),len(used_a)

def insert(base, keys, at):
    if not keys:
        return base
    return (base[:at]+list(keys)+[x for x in base[at:] if x not in keys])[:25]

def selftest():
    a=([10.,20.,30.],[3**-.5]*3)
    assert abs(cosine(a,a)[0]-1)<1e-12 and cosine(a,a)[1]==3
    assert cosine(a,([11.,21.,31.],a[1]))==(0.,0)
    assert cosine(([100.,100.01],[.8,.6]),([100.005],[1.]))==(.8,1)
    base=list(range(25))
    assert insert(base,[25],0)==[25]+base[:24]
    assert insert(base,[8],1)[:3]==[0,8,1]
    assert insert(base,[25,26,27],20)==base[:20]+[25,26,27,20,21]

def write(name,records,fields=None):
    with open(name,'w',newline='',encoding='utf-8') as stream:
        if records or fields:
            writer=csv.DictWriter(stream,fields or list(records[0]))
            writer.writeheader()
            writer.writerows(records)

groups={}
for name,mask,n,expected in [
    ('NP234',df.panel.eq('NP234'),234,.925142),
    ('M76_disjoint',df.cohort.eq('M76_disjoint'),101,.664177),
    ('N75',df.cohort.eq('M76_disjoint')&df.natural_slice,75,.808246)]:
    group=df[mask & ~df.blind]
    assert len(group)==n and abs(group.proxy.mean()-expected)<1e-6
    print(f'EXTLIB_PROXY|{name}|n={n}|mrr={group.proxy.mean():.9f}',flush=True)
    groups[name]=list(zip(group.panel,group.q))

def pol(mode,adduct):
    s=str(mode).strip().lower()
    if s in {'positive','pos','+','1'}:return '+'
    if s in {'negative','neg','-','-1'}:return '-'
    return str(adduct)[-1:] if str(adduct).endswith(('+','-')) else None

def vector(value):
    if isinstance(value,str):
        return [float(x) for x in re.findall(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?',value)]
    return list(value)

def peakset(mz,intensity,packed=None):
    try:
        if packed is None:
            pairs=zip(vector(mz),vector(intensity),strict=True)
        else:
            if isinstance(packed,str):
                try: packed=json.loads(packed)
                except ValueError:
                    vals=vector(packed)
                    pairs=zip(vals[::2],vals[1::2],strict=True)
                    packed=None
            if packed is not None:
                if isinstance(packed,dict):
                    pairs=zip(vector(packed.get('mz',packed.get('mzs'))),vector(packed.get('intensity',packed.get('intensities'))),strict=True)
                else:
                    pairs=((x.get('mz',x.get('m/z')),x.get('intensity')) if isinstance(x,dict) else x for x in packed)
        clean=sorted((float(m),float(y)) for m,y in pairs if math.isfinite(float(m)) and math.isfinite(float(y)) and m>0 and y>0)
        if len(clean)<3:return None
        masses,ints=zip(*clean)
        total=sum(ints)
        return masses,tuple(math.sqrt(y/total) for y in ints)
    except (ValueError,TypeError,OverflowError):
        return None

def number(x):
    try:
        v=float(x)
        return v if math.isfinite(v) and v>0 else None
    except (ValueError,TypeError,OverflowError):
        return None

def canon(s):
    if not isinstance(s,str) or not s.strip():return None
    try:return identity(s)
    except (RuntimeError,ValueError):return None

# Match the existing guard control: nearest precursor within 2 Da, same adduct/polarity.
query={}
needed=set(groups['NP234']+groups['M76_disjoint'])
for tag,slug,*_ in specs:
    obs=pd.read_parquet(one('ground_truth.parquet',slug).parent/'test.parquet')
    donors=defaultdict(list)
    for row in obs.itertuples(index=False):
        key=(str(row.adduct),pol(row.ionization_mode,row.adduct))
        mass=number(row.precursor_mz)
        peaks=peakset(row.ms2_mzs,row.ms2_normalized_intensities)
        if key[1] and mass and peaks:donors[key].append((str(row.molecule_id),mass,peaks))
    candidates=defaultdict(list)
    for (_,sign),rows in donors.items():
        for q,m,p in rows:
            if (tag,q) in needed:candidates[q].append((m,sign,p,rows))
    for q,items in candidates.items():
        query[tag,q,False]=[(m,s,p) for m,s,p,_ in items]
        blind=[]
        for m,s,_,rows in items:
            peers=[(abs(m-other),i,p) for i,(donor,other,p) in enumerate(rows) if donor!=q and abs(m-other)<=2]
            if peers:blind.append((m,s,min(peers)[2]))
        if len(blind)==len(items):query[tag,q,True]=blind
print('EXTLIB_BLIND|paired='+str(sum(k[2] for k in query)),flush=True)

train=pq.ParquetFile(one('train.parquet','enveda-CASMI26-molecule-id-mass-spectra'))
train_smiles=set()
for batch in train.iter_batches(columns=['normalized_smiles']):
    train_smiles.update(batch.column(0).unique().to_pylist())
train_keys={key for s in train_smiles if (key:=canon(s))}
print(f'EXTLIB_TRAIN|canonical={len(train_keys)}',flush=True)

def normalize(s):
    return re.sub(r'[^a-z0-9]','',str(s).lower())

def first(names,*aliases):
    by_name={normalize(c):c for c in names}
    return next((by_name[normalize(c)] for c in aliases if normalize(c) in by_name),None)

libraries={
    'MASSBANK_CC0':('casmi26-massbank-cc0-202603','CC0-1.0'),
    'MASSBANK_HARM':('casmi-2026-spectral-library-massbankharmonized','CC-BY-NC-SA-4.0'),
    'GNPS_CC0':('casmi26-gnps-community-cc0','CC0-1.0'),
}
mass_queries={s:np.sort([m for spectra in query.values() for m,polarity,_ in spectra if polarity==s]) for s in '+-'}
audit=[]
hits_by_lib={}
clean_by_lib={}
for label,(slug,declared) in libraries.items():
    files=[p for p in root.rglob('*.parquet') if slug in p.parts]
    rows=0
    unique=set()
    licenses=Counter()
    enveda=0
    permissive_rows=0
    valid_peaks=0
    eligible_schema=False
    indexed={'+':[],'-':[]}
    structures={}
    for structure_file in files:
        if 'structures' not in structure_file.stem:continue
        try:
            f=pq.ParquetFile(structure_file)
            names=f.schema_arrow.names
            si=first(names,'inchikey','inchikey14','ik14','inchi_key')
            ss=first(names,'canonical_smiles','normalized_smiles','smiles')
            if si and ss:
                for batch in f.iter_batches(columns=[si,ss]):
                    structures.update({str(row[si])[:14]:row[ss] for row in batch.to_pylist() if row[si] and row[ss]})
        except (ValueError,TypeError,OSError,KeyError) as err:
            print(f'EXTLIB_STRUCTURE_ERROR|lib={label}|error={err}',flush=True)
    key_only_rows=0
    for path in files:
        try:
            file=pq.ParquetFile(path)
            cols=file.schema_arrow.names
            print(f'EXTLIB_SCHEMA|lib={label}|file={path.name}|cols={cols}',flush=True)
            sm=first(cols,'normalized_smiles','canonical_smiles','smiles','smiles_canonical')
            ik=first(cols,'inchikey','inchikey14','ik14','inchi_key','inchi_key_14')
            pm=first(cols,'precursor_mz','precursor_mass','parent_mz','pepmass')
            ad=first(cols,'adduct','precursor_type','ion_type')
            mode=first(cols,'ionization_mode','polarity','ion_mode','ionmode')
            mz=first(cols,'ms2_mzs','mzs','peak_mz','peaks_mz','mz_array','fragment_mz','mz')
            intensity=first(cols,'ms2_normalized_intensities','intensities','peak_intensity','peaks_intensity','intensity_array','fragment_intensity','intensity')
            packed=first(cols,'peaks','peak_list','ms2_peaks','spectrum','msms')
            lic=first(cols,'license','record_license','source_license','licence')
            ins=first(cols,'instrument_type','instrument')
            sources=[c for c in cols if normalize(c) in {'source','sourceinstitution','dataset','library','sourcelibrary','instrument','instrumenttype','sourceurl','datasetname'}]
            if not ((sm or ik) and pm and (ad or mode) and ((mz and intensity) or packed)):
                continue
            eligible_schema=True
            use=list(dict.fromkeys(c for c in (sm,ik,pm,ad,mode,mz,intensity,packed,lic,ins,*sources) if c))
            for batch in file.iter_batches(batch_size=8192,columns=use):
                for r in batch.to_pylist():
                    rows+=1
                    key=canon(r.get(sm) or structures.get(str(r.get(ik))[:14]))
                    if not key and r.get(ik):
                        raw=str(r[ik]).upper()[:14]
                        key=raw if re.fullmatch('[A-Z]{14}',raw) else None
                        key_only_rows+=bool(key)
                    if key:unique.add(key)
                    license_value=str(r.get(lic) or ('UNKNOWN' if lic else declared))
                    licenses[license_value]+=1
                    source='; '.join(str(r[c]) for c in sources if r.get(c))
                    blocked=bool(re.search('enveda|casmi26',source,re.I))
                    enveda+=blocked
                    clean=not blocked and normalize(license_value) in {'cc0','cc010','ccby','ccby30','ccby40','creativecommonsattribution40international'}
                    permissive_rows+=clean
                    mass=number(r.get(pm))
                    sign=pol(r.get(mode),r.get(ad))
                    if not (key and mass and sign):continue
                    targets=mass_queries[sign]
                    j=np.searchsorted(targets,mass/(1+1e-5))
                    relevant=j<len(targets) and targets[j]<=mass/(1-1e-5)
                    if relevant or not valid_peaks:
                        peaks=peakset(r.get(mz),r.get(intensity),None if mz and intensity else r.get(packed))
                        if peaks:
                            valid_peaks+=1
                            if relevant:indexed[sign].append((mass,key,peaks,str(r.get(ins) or ''),license_value,source,clean))
        except (ValueError,TypeError,OSError,KeyError) as err:
            print(f'EXTLIB_SCHEMA_ERROR|lib={label}|file={path.name}|error={err}',flush=True)
    status='READY' if eligible_schema and valid_peaks else 'SKIP_SCHEMA'
    record=dict(lib=label,rows=rows,unique_ik14=len(unique),novel_vs_train=len(unique-train_keys),has_peaks=bool(valid_peaks),licenses=json.dumps(licenses.most_common(12)),enveda_rows=enveda,status=status,permissive_rows=permissive_rows,files=len(files),key_only_rows=key_only_rows)
    audit.append(record)
    print('EXTLIB_AUDIT|'+'|'.join(f'{k}={v}' for k,v in record.items()),flush=True)
    write('extlib_audit.csv',audit)
    if status!='READY':continue
    for sign in indexed:indexed[sign].sort(key=lambda x:x[0])
    masses={s:np.array([x[0] for x in v]) for s,v in indexed.items()}
    for q,spectra in query.items():
        hits={}
        clean_hits={}
        for m,sign,peaks in spectra:
            lo=np.searchsorted(masses[sign],m*(1-1e-5),side='left')
            hi=np.searchsorted(masses[sign],m*(1+1e-5),side='right')
            for _,key,p,instrument,license_value,source,clean in indexed[sign][lo:hi]:
                cos,n=cosine(peaks,p)
                if n<3:continue
                hit=(cos,n,key,label,instrument,license_value,source)
                for dest in ([hits,clean_hits] if clean else [hits]):
                    if key not in dest or hit>dest[key]:dest[key]=hit
        hits_by_lib.setdefault(label,{})[q]=hits
        clean_by_lib.setdefault(label,{})[q]=clean_hits

def union(libs):
    out=defaultdict(dict)
    for library in libs.values():
        for q,structs in library.items():
            for k,v in structs.items():
                if k not in out[q] or v>out[q][k]:out[q][k]=v
    return out

def select(arm,ranked,base):
    if not ranked:return 0,[]
    score,n,key,*_=ranked[0]
    margin=score-(ranked[1][0] if len(ranked)>1 else 0.)
    if arm in ('EXT_R1_STRICT','EXT_HYBRID') and score>=.85 and n>=5 and margin>=.05:
        return 0,ranked[:1]
    if arm in ('EXT_R2_LOCK1','EXT_HYBRID') and score>=.75 and n>=4:
        return 1,ranked[:1] if key!=base[0] else []
    if arm in ('EXT_R21_RESCUE','EXT_HYBRID'):
        return 20,[r for r in ranked if r[0]>=.60 and r[2] not in base][:3]
    return 0,[]

def hit_rank(key,order):
    return next((i for i,k in enumerate(order,1) if k==key),0)

def reciprocal(rank):
    return 1./rank if rank else 0.

instruments={(r.panel,r.q):r.instrument for r in real.itertuples(index=False)}
hits=[]
card=[]
full={**hits_by_lib,'ALL_READY_UNION':union(hits_by_lib)}
strict={**clean_by_lib,'ALL_READY_UNION':union(clean_by_lib)}
arms=('EXT_R1_STRICT','EXT_R2_LOCK1','EXT_R21_RESCUE','EXT_HYBRID')
for scope,by_lib in [('all',full),('permissive',strict)]:
    for lib,lookup in by_lib.items():
        for arm in arms:
            outcomes={}
            for panel,q in sorted(needed):
                for blind in (False,True):
                    tag=(panel,q,blind)
                    if blind and (tag not in query or tag not in STATE):continue
                    _,ref,_,sim,_,truth,_=STATE[tag]
                    base=list(map(identity,ref))
                    old_rank=hit_rank(truth,base)
                    ranked=sorted(lookup.get(tag,{}).values(),reverse=True)
                    active=sim is not None and isfinite(sim) and sim<.80
                    at,chosen=select(arm,ranked,base) if active else (0,[])
                    order=insert(base,[h[2] for h in chosen],at)
                    if not active:assert order==base
                    new_rank=hit_rank(truth,order)
                    instrument_wins=set()
                    for h in chosen or ranked[:1]:
                        cos,n,key,source_lib,instrument,license_value,source=h
                        query_instrument=instruments.get((panel,q),'') if not blind else ''
                        qfamily=next((fam for fam in ('tims','orbitrap','qtof','iontrap') if fam in normalize(query_instrument)),None)
                        lfamily=next((fam for fam in ('tims','orbitrap','qtof','iontrap') if fam in normalize(instrument)),None)
                        if key==truth and qfamily and lfamily and qfamily!=lfamily and new_rank and (not old_rank or new_rank<old_rank):
                            instrument_wins.add(truth)
                        hits.append(dict(scope=scope,lib=lib,arm=arm,panel=panel,q=q,blind=blind,sim=sim,active=active,
                            triggered=h in chosen,source_lib=source_lib,key=key,cos=cos,peaks=n,
                            cos_margin_to_2nd_struct=ranked[0][0]-(ranked[1][0] if len(ranked)>1 else 0.),
                            in_k2_top25=key in set(map(identity,ORIGINAL_K2[tag])),instrument=instrument,license=license_value,
                            source=source,base_rank=old_rank,arm_rank=new_rank,missing_k2_truth=key==truth and key not in set(map(identity,ORIGINAL_K2[tag]))))
                    outcomes[tag]=(reciprocal(old_rank),reciprocal(new_rank),instrument_wins)
            for cohort,items in groups.items():
                x=np.array([outcomes[*k,False][:2] for k in items])
                d=x[:,1]-x[:,0]
                paired=[(d[i],outcomes[*k,True][1]-outcomes[*k,True][0]) for i,k in enumerate(items) if (*k,True) in outcomes]
                pair=np.array(paired) if paired else np.empty((0,2))
                idx=np.random.default_rng(12012).integers(0,len(d),size=(5000,len(d)))
                lo,hi=np.quantile(d[idx].mean(axis=1),[.025,.975])
                card.append(dict(scope=scope,lib=lib,arm=arm,cohort=cohort,recall25=float((x[:,1]>0).mean()),mrr=float(x[:,1].mean()),delta=float(d.mean()),lo=float(lo),hi=float(hi),
                    wins=int((d>0).sum()),losses=int((d<0).sum()),lost_first=int(((x[:,0]==1)&(x[:,1]<1)).sum()),new_first=int(((x[:,0]<1)&(x[:,1]==1)).sum()),
                    drop_best=float((d.sum()-max(0.,max(d)))/(len(d)-1)),blind_delta=float(pair[:,1].mean()) if paired else None,
                    real_minus_blind=float((pair[:,0]-pair[:,1]).mean()) if paired else None,n_blind=len(paired),
                    cross_instrument_wins=len(set().union(*(outcomes[*k,False][2] for k in items)))))
write('extlib_scorecard.csv',card)
write('extlib_hits.csv',hits)
passing=[]
for lib in strict:
    for arm in arms:
        nr,mr,nn=[next(r for r in card if (r['scope'],r['lib'],r['arm'],r['cohort'])==('permissive',lib,arm,c)) for c in groups]
        confirming=[r for r in (mr,nn) if r['delta']>0]
        if nr['delta']>=.002 and nr['cross_instrument_wins']>=2:confirming.append(nr)
        if not any(r['lost_first'] for r in (nr,mr,nn)) and nr['delta']>=0 and any((r['real_minus_blind'] or 0)>0 for r in confirming):
            passing.append((max(r['delta'] for r in confirming),lib,arm))
if passing:
    _,lib,arm=max(passing)
    print(f'PROMOTE_EXTLIB_SUB_Q9={lib}:{arm}',flush=True)
else:
    print('EXTLIB_NO_CLEAN_LIFT',flush=True)
