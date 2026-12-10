from collections import Counter, defaultdict
from itertools import combinations
import time
from rdkit import DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')
started=time.perf_counter()
truth=pd.read_parquet(cache/'ground_truth.parquet').set_index('query_id',verify_integrity=True)
direct=json.loads((cache/'direct_lib_sim.json').read_text())
frame=pd.read_csv(cache/'m1_submission.csv',dtype=str,keep_default_na=False)
anchor=dict(zip(frame.molecule_id,frame.smiles.str.split(';')))
ids=list(truth.index)
if len(ids)!=150 or set(ids)!=set(anchor): raise ValueError('Unexpected M76 denominator')
low={q for q in ids if q in direct and np.isfinite(direct[q]) and direct[q]<.80}
high={q for q in ids if q in direct and np.isfinite(direct[q]) and direct[q]>=.80}
gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
@lru_cache(None)
def mol(s):return Chem.MolFromSmiles(s)
@lru_cache(None)
def formula(s):return rdMolDescriptors.CalcMolFormula(mol(s)) if mol(s) is not None else ''
@lru_cache(None)
def key(s):return Chem.MolToInchiKey(mol(s))[:14] if mol(s) is not None else ''
@lru_cache(None)
def fp(s):return gen.GetFingerprint(mol(s)) if mol(s) is not None else None
def sims(s,others):
    a=fp(s)
    return np.asarray([DataStructs.TanimotoSimilarity(a,b) if a is not None and b is not None else 0. for b in others])
def reorder(row,values,weight,lock):
    prior=zscores([1/(i+1) for i in range(len(row))])
    scores=np.asarray(prior)+weight*np.asarray(zscores(values))
    return row[:int(lock)]+[row[i] for i in sorted(range(int(lock),len(row)),key=lambda i:(-scores[i],i))]
def rr(q,row):
    target=canonical(str(truth.at[q,'true_smiles']))
    unique=list(dict.fromkeys(x for s in row[:25] if (x:=canonical(s))))
    return 1/(unique.index(target)+1) if target in unique else 0.
base=np.asarray([rr(q,anchor[q]) for q in ids])
miss={q for q,v in zip(ids,base) if v==0.}
if len(miss)!=20: raise ValueError(f'Unexpected M1 missing count {len(miss)}')
draws=np.random.default_rng(76).integers(len(ids),size=(1000,len(ids)))
is_low=np.array([q in low for q in ids])
is_high=np.array([q in high for q in ids])
def score(name,rows,secs,blind=None):
    vals=np.asarray([rr(q,rows[q]) for q in ids])
    delta=vals-base
    lo,hi=np.quantile(delta[draws].mean(axis=1),[.025,.975])
    print(f'M76_2026_LAB|arm={name}|MRR25={vals.mean():.6f}|Recall25={(vals>0).mean():.6f}|delta_mrr={delta.mean():.6f}|live_ge80={vals[is_high].mean():.6f}|live_lt80={vals[is_low].mean():.6f}|lt80_delta={delta[is_low].mean():.6f}|rescues={(delta>0).sum()}|damages={(delta<0).sum()}|lo={lo:.6f}|hi={hi:.6f}|blind_delta={blind if blind is not None else "NA"}|ms_per_mol={1000*secs/len(ids):.3f}',flush=True)
    return float(vals.mean())
score('M1',anchor,0.)

TYPES={1:Chem.BondType.SINGLE,2:Chem.BondType.DOUBLE,3:Chem.BondType.TRIPLE}
def change_bond(rw,a,b,delta):
    bond=rw.GetBondBetweenAtoms(a,b)
    order=int(bond.GetBondTypeAsDouble()) if bond is not None else 0
    new=order+delta
    if not 0<=new<=3:return False
    if bond is not None:rw.RemoveBond(a,b)
    if new:rw.AddBond(a,b,TYPES[new])
    return True

@lru_cache(maxsize=768)
def switches(s):
    src=mol(s)
    if src is None or src.GetNumHeavyAtoms()>35 or len(Chem.GetMolFrags(src))!=1:return ()
    if any(a.GetFormalCharge() or a.GetIsotope() or a.GetNumRadicalElectrons() for a in src.GetAtoms()):return ()
    m=Chem.Mol(src)
    Chem.RemoveStereochemistry(m)
    try:Chem.Kekulize(m,clearAromaticFlags=True)
    except ValueError:return ()
    hs=[a.GetTotalNumHs() for a in m.GetAtoms()]
    val=[int(a.GetTotalValence()) for a in m.GetAtoms()]
    for a,h in zip(m.GetAtoms(),hs):
        a.SetNoImplicit(True)
        a.SetNumExplicitHs(h)
    bonds=[(b.GetBeginAtomIdx(),b.GetEndAtomIdx()) for b in m.GetBonds()]
    edits_a=[]
    for (u,v),(w,z) in combinations(bonds,2):
        if len({u,v,w,z})==4:
            edits_a.extend([(((u,v,-1),(w,z,-1),(u,w,1),(v,z,1)),None),
                            (((u,v,-1),(w,z,-1),(u,z,1),(v,w,1)),None)])
    edits_b=[]
    for u,h in enumerate(hs):
        if not h or m.GetAtomWithIdx(u).GetAtomicNum() not in (6,7,8):continue
        for v,w in bonds:
            if u in (v,w):continue
            if m.GetAtomWithIdx(w).GetAtomicNum() in (6,7,8):edits_b.append((((v,w,-1),(u,v,1)),(u,w)))
            if m.GetAtomWithIdx(v).GetAtomicNum() in (6,7,8):edits_b.append((((v,w,-1),(u,w,1)),(u,v)))
    variants={}
    rng=np.random.default_rng(int.from_bytes(key(s)[:8].encode(),'little'))
    for edits in (edits_a,edits_b):
        accepted=0
        for i in rng.permutation(len(edits))[:120]:
            delta,hmove=edits[i]
            rw=Chem.RWMol(m)
            if not all(change_bond(rw,*change) for change in delta):continue
            if hmove:
                u,w=hmove
                rw.GetAtomWithIdx(u).SetNumExplicitHs(hs[u]-1)
                rw.GetAtomWithIdx(w).SetNumExplicitHs(hs[w]+1)
            x=rw.GetMol()
            try:
                Chem.SanitizeMol(x)
                if len(Chem.GetMolFrags(x))!=1 or rdMolDescriptors.CalcMolFormula(x)!=formula(s):continue
                if any(a.GetNumRadicalElectrons() or int(a.GetTotalValence())!=val[a.GetIdx()] for a in x.GetAtoms()):continue
                sm=Chem.MolToSmiles(x,isomericSmiles=False)
                k=key(sm)
            except (ValueError,RuntimeError):continue
            if not k or k==key(s) or k in variants:continue
            variants[k]=sm
            accepted+=1
            if accepted>=35:break
    return tuple(variants.items())

def generate(q,target_formula):
    row=anchor[q]
    existing={key(s) for s in row}
    seeds=[]
    seed_keys=set()
    for s in row:
        k=key(s)
        if k and k not in seed_keys and formula(s)==target_formula and mol(s).GetNumHeavyAtoms()<=35:
            seeds.append(s)
            seed_keys.add(k)
            if len(seeds)==5:break
    if not seeds:return [],0
    counts=Counter()
    candidates={}
    sf=[fp(s) for s in seeds]
    weights=1/(np.arange(len(seeds))+1)
    for seed in seeds:
        for k,sm in switches(seed):
            if k not in existing:
                counts[k]+=1
                candidates[k]=sm
    order=sorted(candidates,key=lambda k:(-counts[k],-float(sims(candidates[k],sf)@weights/weights.sum()),k))
    return [candidates[k] for k in order],len(seeds)
t=time.perf_counter()
novel={q:generate(q,formula(anchor[q][0]))[0] for q in sorted(low)}
deploy_elapsed=time.perf_counter()-t
oracle={}
for q in sorted(miss):
    target=str(truth.at[q,'true_smiles'])
    oracle[q]=generate(q,formula(target))
reach=sum(key(str(truth.at[q,'true_smiles'])) in {key(s) for s in row} for q,(row,_) in oracle.items())
reach10=sum(key(str(truth.at[q,'true_smiles'])) in {key(s) for s in row[:10]} for q,(row,_) in oracle.items())
print(f'M76_2026_LAB|GEMS_REACH|miss={len(miss)}|seeded={sum(n>0 for _,n in oracle.values())}|recovered={reach}|top10={reach10}|deploy_lt80={len(low)}|deploy_generated={sum(bool(s) for s in novel.values())}|attempt_cap_per_type=120|candidate_cap_per_type=35|ms_per_mol={(time.perf_counter()-t)*1000/len(ids):.3f}',flush=True)
for k in (5,10):
    rows=dict(anchor)
    for q,new in novel.items():
        present={canonical(s) for s in anchor[q]}
        append=[]
        for s in new:
            c=canonical(s)
            if c and c not in present:
                append.append(s);present.add(c)
            if len(append)>=k:break
        if append:rows[q]=anchor[q][:min(len(anchor[q]),25-len(append))]+append
    score(f'GEMS_TAIL{k}',rows,deploy_elapsed)

spectra=pd.read_parquet(cache/'test.parquet',columns=['molecule_id','precursor_mz','ms2_mzs','ms2_normalized_intensities'])
def peaksets(row):
    x=np.asarray(row.ms2_mzs,dtype=float)
    w=np.asarray(row.ms2_normalized_intensities,dtype=float)
    ok=np.isfinite(x)&np.isfinite(w)&(x>0)&(w>0)
    x,w=x[ok],w[ok]
    if not len(x):return x,w
    order=np.argsort(-w,kind='stable')[:64]
    x,w=x[order],np.sqrt(w[order])
    order=np.argsort(x,kind='stable')
    return x[order],w[order]/np.linalg.norm(w)
def modcos(a,b):
    x,w,pm=a
    y,v,pn=b
    if not len(x) or not len(y):return 0.
    options={}
    for shift in (0.,pm-pn):
        left=np.searchsorted(y,x-shift-.01)
        right=np.searchsorted(y,x-shift+.01,side='right')
        for i,(l,r) in enumerate(zip(left,right)):
            for j in range(l,r):options[i,j]=w[i]*v[j]
    used1,used2=set(),set()
    total=0.
    for (i,j),value in sorted(options.items(),key=lambda p:(-p[1],p[0])):
        if i not in used1 and j not in used2:
            total+=value;used1.add(i);used2.add(j)
    return min(1.,float(total))
t=time.perf_counter()
qs=defaultdict(list)
for row in spectra.itertuples(index=False):
    x,w=peaksets(row)
    if np.isfinite(row.precursor_mz):qs[str(row.molecule_id)].append((x,w,float(row.precursor_mz)))
links=defaultdict(list)
for a,b in combinations(ids,2):
    sim=max((modcos(x,y) for x in qs[a] for y in qs[b]),default=0.)
    if sim>=.60:
        links[a].append((b,sim**4))
        links[b].append((a,sim**4))
print(f'M76_2026_LAB|NETWORK_EDGES|edges={sum(map(len,links.values()))//2}|lt80_linked={sum(bool(links[q]) for q in low)}|lt80_high_linked={sum(any(n in high for n,_ in links[q]) for q in low)}',flush=True)
rng=np.random.default_rng(91)
for tag,donors in [('all',set(ids)),('high',high)]:
    donor_order=sorted(donors)
    perm=dict(zip(donor_order,rng.permutation(donor_order)))
    maps=[{},{}]
    for q in sorted(low):
        edges=[(n,w) for n,w in links[q] if n in donors]
        if not edges:continue
        w=np.array([v for _,v in edges]); w=w/w.sum()
        for dst,blind in zip(maps,(False,True)):
            neighbors=[fp(anchor[perm[n] if blind else n][0]) for n,_ in edges]
            dst[q]=[float(sims(s,neighbors)@w) for s in anchor[q]]
    for weight in (.25,.50):
        for keep in (False,True):
            name=f'CONGENER_{tag}_{weight:.2f}_keep{int(keep)}'
            outcomes=[{q:reorder(row,values[q],weight,keep) if q in values else row for q,row in anchor.items()} for values in maps]
            blind_mrr=score(name+'_blind',outcomes[1],time.perf_counter()-t)
            real=float(np.mean([rr(q,outcomes[0][q]) for q in ids]))
            score(name,outcomes[0],time.perf_counter()-t,f'{real-blind_mrr:+.6f}')
t=time.perf_counter()
medoid={}
for q in sorted(low):
    row=anchor[q]
    seeds=[fp(s) for s in row[:10]]
    w=1/(np.arange(len(seeds))+1)
    medoid[q]=[float(sims(s,seeds)@w-(w[i] if i<len(seeds) and fp(s) is not None else 0.)) for i,s in enumerate(row)]
for weight in (.20,.40):
    for keep in (False,True):
        rows={q:reorder(row,medoid[q],weight,keep) if q in medoid else row for q,row in anchor.items()}
        score(f'GLMR_MEDOID_{weight:.2f}_keep{int(keep)}',rows,time.perf_counter()-t)

