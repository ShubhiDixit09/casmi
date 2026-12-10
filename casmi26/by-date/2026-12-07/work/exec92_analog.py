import hashlib
import signal
import time
from collections import defaultdict
from scipy import sparse
import lightgbm as lgb
import pyarrow as pa
import pyarrow.parquet as pq

START=time.monotonic()
WORK=Path('/kaggle/working')
def hard_stop(*_):
    raise SystemExit('ANALOG_GUARD|reason=2.5h_hard_limit')
signal.signal(signal.SIGALRM,hard_stop)
signal.alarm(9000)
TRAIN=next(p for p in Path('/kaggle/input').rglob('train.parquet') if 'competitions' in p.parts or 'enveda-CASMI26-molecule-id-mass-spectra' in p.parts)
split=json.loads(HOLDOUT_JSON)
hold=set(split['np_examples'])|set(split['coconut'])
aliases=hold|set(split.get('excluded_aliases',[]))
if len(hold)!=750:raise RuntimeError(f'Invalid holdout key count {len(hold)}')
columns=['ingest_lib','inchikey14','normalized_smiles','adduct','precursor_mz','ms2_mzs','ms2_normalized_intensities']
def hash_key(s):
    return int.from_bytes(hashlib.blake2b(str(s).encode(),digest_size=8).digest(),'little')

index_started=time.monotonic()
# Read a reproducible donor subset from the verified competition-only zero-overlap cache.
# Use raw key hashing to choose the subset, then canonicalize and group all included keys.
source=pq.ParquetFile(cache/'train.parquet')
ids_cache={}
rep_counts={}
pieces=[]
origin=defaultdict(str)
for batch in source.iter_batches(columns=columns,batch_size=32768):
    frame=batch.to_pandas()
    frame=frame[frame.adduct.isin(core.ADDUCT_MASS)&~frame.inchikey14.isin(aliases)]
    wanted=frame.inchikey14.map(lambda x:hash_key(x)%5==0)
    for sm in frame.loc[wanted,'normalized_smiles'].unique():
        if sm not in ids_cache:
            ids_cache[sm]=core.ik14(sm) if isinstance(sm,str) else None
    f=frame.loc[wanted].copy()
    f['inchikey14']=f.normalized_smiles.map(ids_cache)
    f=f[f.inchikey14.notna()&~f.inchikey14.isin(aliases)]
    key=list(zip(f.inchikey14,f.adduct))
    mask=[]
    for k in key:
        count=rep_counts.get(k,0)
        mask.append(count<2)
        rep_counts[k]=count+1
    f=f.loc[mask]
    if not f.empty:
        pieces.append(f)
        for a,b in zip(f.inchikey14,f.ingest_lib):origin[a]=str(b)
clean=pd.concat(pieces,ignore_index=True)
if set(clean.inchikey14)&hold:raise RuntimeError('Held-out key leaked into donor index')
idx_file=WORK/'analog_donor_subset.parquet'
clean.to_parquet(idx_file,index=False)
del clean,pieces,ids_cache
lib=core.library_from_parquet(str(idx_file),skip_libs=())
idx_file.unlink()
keys=lib.structs.ik14.to_numpy()
if set(keys)&aliases:raise RuntimeError('Holdout overlap after index build')
folds=np.array([hash_key('fold:'+k)%5 for k in keys],dtype=np.int8)
donor_folds=folds[lib.struct]
by_struct=defaultdict(list)
for i,x in enumerate(lib.struct):
    if len(by_struct[int(x)])<core.MAX_QUERY_SPECTRA:by_struct[int(x)].append(i)
rev={v:k for k,v in lib.add_codes.items()}
offset=np.asarray(lib.off)
adduct_offsets=np.array([core.ADDUCT_MASS[rev[int(a)]] for a in lib.adduct])
neutral=lib.prec-adduct_offsets
binned={}
for code,(rows,_precs) in lib.by_adduct.items():
    binned[code]=(rows,np.floor(neutral[rows]/.05).astype(np.int32))
BIN=.02
WIDTH=100001
rowids=np.repeat(np.arange(len(lib.prec),dtype=np.int32),np.diff(offset))
peak=(np.rint(lib.mz/BIN).astype(np.int32))
loss=np.rint((np.repeat(lib.prec,np.diff(offset))-lib.mz)/BIN).astype(np.int32)
def csr(b):
    keep=(b>=0)&(b<WIDTH)
    x=sparse.csr_matrix((lib.it[keep].astype(np.float32),(rowids[keep],b[keep])),shape=(len(lib.prec),WIDTH))
    norm=np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    return x.multiply(np.divide(1,norm,out=np.zeros_like(norm),where=norm>0)[:,None]).tocsr()
frags,losses=csr(peak),csr(loss)
del rowids,peak,loss
delta=np.asarray(core.DELTAS,dtype=float)
def qvec(peaks,intensities):
    b=np.rint(peaks/BIN).astype(np.int32)
    use=(b>=0)&(b<WIDTH)
    q=sparse.csr_matrix((intensities[use].astype(np.float32),(b[use],np.zeros(use.sum(),dtype=np.int32))),shape=(WIDTH,1))
    norm=float(np.sqrt(q.multiply(q).sum()))
    return q/norm if norm else q
def near(specs,fold,own):
    best={}
    for ad,p,m,it in specs:
        code=lib.add_codes.get(ad)
        if code is None:continue
        rows,bins=binned[code]
        mass=p-core.ADDUCT_MASS[ad]
        target=np.floor((mass-delta)/.05).astype(np.int32)
        lo=np.searchsorted(bins,target-1)
        hi=np.searchsorted(bins,target+1,side='right')
        valid=[rows[a:b] for a,b in zip(lo,hi) if b>a]
        if not valid:continue
        cand=np.unique(np.concatenate(valid))
        diff=mass-lib.structs.mass.to_numpy()[lib.struct[cand]]
        dsort=np.sort(delta)
        dl=np.clip(np.searchsorted(dsort,diff),1,len(dsort)-1)
        match=np.minimum(abs(diff-dsort[dl]),abs(diff-dsort[dl-1]))<=max(.006,mass*1e-5)
        cand=cand[match&(abs(lib.prec[cand]-(p-diff))<=.012)&(donor_folds[cand]!=fold)&(lib.struct[cand]!=own)]
        if not len(cand):continue
        direct=(frags[cand]@qvec(m,it)).toarray().ravel()
        shifted=(losses[cand]@qvec(p-m,it)).toarray().ravel()
        approx=np.maximum(direct,shifted)
        take=np.argsort(-approx,kind='stable')[:48]
        for r in cand[take]:
            lm,li=lib.peaks(r)
            sc,nm=core.modcos(m,it,lm,li,p-lib.prec[r],core.FRAG_TOL)
            a=int(lib.struct[r])
            if nm>=core.MIN_MATCH and sc>=core.MIN_SCORE and sc>best.get(a,(0.,0,0.))[0]:
                best[a]=(float(sc),int(nm),float(mass-lib.structs.mass.iloc[a]))
    return [(s,*v) for s,v in sorted(best.items(),key=lambda kv:(-kv[1][0],kv[0]))[:12]]

def specs_for(i):
    return [(rev[int(lib.adduct[r])],float(lib.prec[r]),*lib.peaks(r)) for r in by_struct[i]]
def features(specs,donors,k):
    c=core.generate_candidates(lib,donors[:k])
    if c.empty:return c
    # Keep deterministic donor-linked paths before scoring costly fragment features.
    c=c.sort_values(['nb_sc','nb_rank','ik14'],ascending=[False,True,True],kind='stable')
    keys=c.ik14.drop_duplicates().head(100)
    return core.features(c.loc[c.ik14.isin(keys)],specs)
print(f'ANALOG_INDEX|donors={len(keys)}|spectra={len(lib.prec)}|holdout_overlap=0|feature_schema={",".join(core.FEATS)}|secs={time.monotonic()-index_started:.2f}',flush=True)
rng=np.random.default_rng(92)
strata=defaultdict(list)
for i,k in enumerate(keys):
    r=by_struct[i][0]
    strata[(int(folds[i]),rev[int(lib.adduct[r])],int(neutral[r]//100),origin.get(k,''))].append(i)
pool=[]
for members in strata.values():
    perm=rng.permutation(members)
    pool.extend((j/len(perm),float(rng.random()),int(v)) for j,v in enumerate(perm))
query_ids=[v for _,_,v in sorted(pool)[:4000]]
if len(query_ids)!=4000:raise RuntimeError('Could not construct stratified 4,000-query cohort')
primary={i:specs_for(i)[0] for i in query_ids}
match_by_adduct=defaultdict(list)
for j,a in primary.items():match_by_adduct[a[0]].append((a[1],j))
for ad in match_by_adduct:match_by_adduct[ad].sort()
def shuffle_specs(i,specs):
    out=[]
    for ad,p,m,it in specs:
        peers=match_by_adduct.get(ad,[])
        if not peers:return None
        mass,js=zip(*peers)
        left,right=np.searchsorted(mass,[p-2.,p+2.])
        others=[j for j in js[left:right] if j!=i]
        if not others:return None
        _,_,mz,w=primary[others[hash_key(f'{i}:{ad}:{p}')%len(others)]]
        out.append((ad,p,mz,w))
    return out
def collect(i):
    specs=specs_for(i)
    folded=int(folds[i])
    don=near(specs,folded,i)
    blind=shuffle_specs(i,specs)
    blind_don=near(blind,folded,i) if blind else []
    result=[]
    for k in (8,12):
        for is_blind,ss,dd in [(False,specs,don),(True,blind,blind_don)]:
            if ss is None:continue
            f=features(ss,dd,k)
            if f.empty:continue
            f['query']=i
            f['fold']=folded
            f['y']=f.ik14.eq(keys[i]).astype(np.int8)
            f['n']=k
            f['blind']=is_blind
            result.append(f[['query','fold','y','n','blind','ik14',*core.FEATS]])
    return result,blind is not None
stage=time.monotonic()
probe=[]
records=[]
blind_ids=[]
for i in query_ids[:20]:
    rows,b=collect(i)
    records.extend(rows)
    if b:blind_ids.append(i)
    probe.append(i)
seconds=max(time.monotonic()-stage,.001)
qps=20/seconds
eta=4000/qps/60
print(f'ANALOG_PROBE|qps={qps:.6f}|eta_4000_min={eta:.3f}|probe_queries=20',flush=True)
if eta>120:
    print('ANALOG_GUARD|reason=probe_eta_gt_120m|status=ABORT',flush=True)
    raise SystemExit(0)
cap=max(20,min(4000,int(2600*qps)))
used=probe.copy()
for i in query_ids[20:cap]:
    if time.monotonic()-stage>=2700:break
    rows,b=collect(i)
    records.extend(rows)
    if b:blind_ids.append(i)
    used.append(i)
    if len(used)%200==0:print(f'ANALOG_PROGRESS|queries={len(used)}|planned={cap}',flush=True)
table=pd.concat(records,ignore_index=True)
features15=core.FEATS
if list(features15)!=['n_nb','max_sc','sum_sc','min_rank','max_nm','min_steps','n_alt','frag','frag_rank','frag_gap','n_cands','path_code','q_best_sc','sc_gap','atoms']:
    raise RuntimeError('Unexpected training feature schema')
def fit(rows):
    rows=rows.sort_values('query',kind='stable')
    if not len(rows) or rows.y.nunique()!=2:raise RuntimeError('Insufficient positive and negative candidates for fit')
    model=lgb.LGBMRanker(objective='lambdarank',max_depth=4,num_leaves=15,min_child_samples=40,
                         reg_lambda=5.,n_estimators=120,random_state=92,verbosity=-1,n_jobs=4)
    model.fit(rows[features15],rows.y,group=rows.groupby('query',sort=False).size().to_list())
    return model
table['oof']=np.nan
models={}
for k in (8,12):
    for fold in range(5):
        train=table.n.eq(k)&~table.blind&table.fold.ne(fold)
        test=table.n.eq(k)&table.fold.eq(fold)
        if test.any():table.loc[test,'oof']=fit(table.loc[train]).predict(table.loc[test,features15])
    models[k]=fit(table.loc[table.n.eq(k)&~table.blind])
if not np.isfinite(table.oof).all():raise RuntimeError('OOF prediction missing or nonfinite')
def reciprocal(data,ids):
    result={}
    for q,group in data.groupby('query'):
        y=group.sort_values('oof',ascending=False,kind='stable').y.to_numpy()
        pos=np.flatnonzero(y[:25])
        result[q]=1/(pos[0]+1) if len(pos) else 0.
    return np.array([result.get(i,0.) for i in ids])
a,b=[reciprocal(table.loc[table.n.eq(k)&~table.blind],used) for k in (8,12)]
delta=b-a
draws=rng.integers(len(used),size=(1000,len(used)))
lo,hi=np.quantile(delta[draws].mean(axis=1),[.025,.975])
bl=reciprocal(table.loc[table.n.eq(12)&table.blind],blind_ids)
rl=reciprocal(table.loc[table.n.eq(12)&~table.blind],blind_ids)
print(f'ANALOG_OOF|n={len(used)}|n8_mrr25={a.mean():.6f}|n12_mrr25={b.mean():.6f}|lo={lo:.6f}|hi={hi:.6f}|blind_n={len(bl)}|blind_mrr={bl.mean() if len(bl) else float("nan"):.6f}|blind_delta={(rl-bl).mean() if len(bl) else float("nan"):.6f}',flush=True)
# Deployment threshold calibration uses only OOF rows. Maximize query-weighted
# balanced accuracy for truth/decoy agreement, separate from ranking evaluation.
r=table.loc[table.n.eq(12)&~table.blind]
candidates=np.unique(np.quantile(r.oof,np.linspace(0,1,101)))
w=1/r.groupby('query').oof.transform('size').to_numpy()
y=r.y.to_numpy().astype(bool)
p=r.oof.to_numpy()
def quality(t):
    hit=p>=t
    return .5*(w[y&hit].sum()/w[y].sum()+w[~y&~hit].sum()/w[~y].sum())
threshold=max(candidates,key=lambda t:(quality(t),float(t)))
model_path=WORK/'analog_ranker_clean.txt'
models[12].booster_.save_model(str(model_path))
table.to_parquet(WORK/'analog_oof_predictions.parquet',index=False)
if (cache/'ground_truth.parquet').exists():
    truth=pd.read_parquet(cache/'ground_truth.parquet')
    grouping=pd.read_parquet(cache/'test.parquet')
    eligible=truth.loc[truth.key.isin(hold)&~truth.key.isin(set(keys))]
    outs=[]
    for row in eligible.itertuples(index=False):
        ss=[]
        for spec in grouping[grouping.molecule_id.eq(row.query_id)].head(6).itertuples(index=False):
            m,it=core.top_peaks(spec.ms2_mzs,spec.ms2_normalized_intensities,spec.precursor_mz)
            if len(m)>=3:ss.append((spec.adduct,spec.precursor_mz,m,it))
        donor=near(ss,-1,-1)
        vals=[]
        for k in (8,12):
            f=features(ss,donor,k)
            if f.empty:vals.append(0.);continue
            order=np.argsort(-models[k].predict(f[features15]),kind='stable')[:25]
            hit=np.flatnonzero(f.ik14.iloc[order].eq(row.key).to_numpy())
            vals.append(1/(hit[0]+1) if len(hit) else 0.)
        outs.append(vals)
    if outs:
        ev=np.asarray(outs);d=ev[:,1]-ev[:,0];ix=rng.integers(len(ev),size=(1000,len(ev)))
        l,h=np.quantile(d[ix].mean(axis=1),[.025,.975])
        print(f'ANALOG_MASKED_M76|n={len(ev)}|n8_mrr25={ev[:,0].mean():.6f}|n12_mrr25={ev[:,1].mean():.6f}|lo={l:.6f}|hi={h:.6f}',flush=True)
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
manifest=dict(feature_order=features15,holdout_overlap=0,holdout_sha256=hashlib.sha256(HOLDOUT_JSON.encode()).hexdigest(),
              split_sha256=hashlib.sha256(json.dumps([(keys[i],int(folds[i])) for i in used],separators=(',',':')).encode()).hexdigest(),
              checkpoint_sha256=digest(model_path),threshold=float(threshold),threshold_method='query_weighted_OOF_balanced_accuracy',
              n_queries=len(used),donors=len(keys),source='M76 v4 competition-only canonical-masked train cache',
              n8_mrr=float(a.mean()),n12_mrr=float(b.mean()),paired_ci=[float(lo),float(hi)])
(WORK/'analog_manifest.json').write_text(json.dumps(manifest,indent=2))
print(f'ANALOG_EXPORT|sha256={manifest["checkpoint_sha256"]}|threshold={threshold:.6f}|holdout_overlap=0|seconds={time.monotonic()-START:.2f}',flush=True)
signal.alarm(0)

