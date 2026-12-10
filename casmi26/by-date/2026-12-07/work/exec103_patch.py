import ast,json
from pathlib import Path

path=Path('casmi26_gold/analog_n12_clean_refit/notebook.ipynb')
nb=json.loads(path.read_text(encoding='utf-8-sig'))
cell=next(c for c in nb['cells'] if 'INDEX_CAP=2700' in ''.join(c['source']))
s=''.join(cell['source'])
def change(old,new):
    global s
    if s.count(old)!=1: raise ValueError(old[:180])
    s=s.replace(old,new,1)

change("source=pq.ParquetFile(cache/'train.parquet')", """competition_train=[p for p in Path('/kaggle/input').rglob('train.parquet')
                   if 'enveda-casmi26-molecule-id-mass-spectra' in str(p).lower()]
if len(competition_train)!=1:raise RuntimeError(f'Ambiguous competition train mount: {competition_train}')
source=pq.ParquetFile(competition_train[0])""")
change('Unexpected masked competition train','Unexpected competition train')
change('donor_key_fraction=0.20','donor_key_fraction=1.00')
change('    raw_keys={}\n','')
change("""        for key in f.inchikey14.unique():
            if key not in raw_keys:raw_keys[key]=hash_key(key)%5==0
        unique.update(x for x in f.loc[f.inchikey14.map(raw_keys).eq(True),'normalized_smiles'] if isinstance(x,str))""",
       """        unique.update(x for x in f.normalized_smiles if isinstance(x,str))""")
a=s.index('    select_keys=pa.array')
b=s.index('    scanned=0',a)
s=s[:a]+"""    # Fixed-width slots retain one winner per canonical structure and adduct.
    n_buckets=len(donor_names)*len(adduct_names)
    rep_count=np.zeros(n_buckets,dtype=np.int32)
    rep_signal=np.zeros(n_buckets,dtype=np.float32)
    spectra_by_bucket={}
    alias_values=pa.array(sorted(aliases),type=pa.string())
"""+s[b:]
change("raw_ok=numpy_column(pc.is_in(batch.column('inchikey14'),value_set=select_keys))",
       "raw_ok=numpy_column(pc.is_valid(batch.column('inchikey14'))) & ~numpy_column(pc.is_in(batch.column('inchikey14'),value_set=alias_values))")
a=s.index('        order=np.argsort(buckets')
b=s.index('        lengths=ml[selected]',a)
s=s[:a]+s[b:]
a=s.index('        order=np.lexsort((-it,pos))')
b=s.index("    tick('mass_bins'",a)
s=s[:a]+"""        rich_counts=np.bincount(pos,minlength=len(selected))
        signal_sums=np.bincount(pos,weights=it,minlength=len(selected)).astype(np.float32)
        eligible=(rich_counts>=3)&((rich_counts>rep_count[buckets])|
                  ((rich_counts==rep_count[buckets])&(signal_sums>rep_signal[buckets])))
        winners=np.flatnonzero(eligible)
        if not len(winners):
            tick('spectra_top30_arrow',scanned,total)
            continue
        order=winners[np.lexsort((winners,-signal_sums[winners],-rich_counts[winners],buckets[winners]))]
        winner_buckets=buckets[order]
        order=order[np.r_[True,winner_buckets[1:]!=winner_buckets[:-1]]]
        winner_buckets=buckets[order]
        rep_count[winner_buckets]=rich_counts[order]
        rep_signal[winner_buckets]=signal_sums[order]
        remap=np.full(len(selected),-1,dtype=np.int32)
        remap[order]=np.arange(len(order))
        pos=remap[pos]
        keep=pos>=0
        mz,it,pos=mz[keep],it[keep],pos[keep]
        top_order=np.lexsort((-it,pos))
        mz,it,pos=mz[top_order],it[top_order],pos[top_order]
        counts=np.bincount(pos,minlength=len(order))
        starts=np.cumsum(counts)-counts
        keep=np.arange(len(pos))-starts[pos]<core.TOPK
        mz,it,pos=mz[keep],np.sqrt(it[keep]),pos[keep]
        mz_order=np.lexsort((mz,pos))
        mz,it,pos=mz[mz_order],it[mz_order],pos[mz_order]
        norms=np.sqrt(np.bincount(pos,weights=it*it,minlength=len(order)))
        it=(it/norms[pos]).astype(np.float32,copy=False)
        ptr=np.r_[0,np.cumsum(np.bincount(pos,minlength=len(order)))]
        names=numpy_column(batch.column('ingest_lib'))[selected[order]]
        for j,(bucket,row) in enumerate(zip(winner_buckets,order)):
            window=slice(ptr[j],ptr[j+1])
            spectra_by_bucket[int(bucket)]=(prec[row],str(names[j]),mz[window].copy(),it[window].copy())
        tick('spectra_top30_arrow',scanned,total)
    if scanned!=total or not spectra_by_bucket:raise RuntimeError('Incomplete or empty donor scan')
    buckets=np.array(sorted(spectra_by_bucket),dtype=np.int64)
    used_slots,new=np.unique(buckets//len(adduct_names),return_inverse=True)
    keys=donor_names[used_slots]
    if set(keys)&aliases:raise RuntimeError('Holdout overlap after index build')
    records=[spectra_by_bucket[k] for k in buckets]
    origin={donor_names[b//len(adduct_names)]:record[1] for b,record in zip(buckets,records)}
    structs=pd.DataFrame([(k,*representative[k]) for k in keys],columns=['ik14','smiles','mass'])
    ptr=np.r_[0,np.cumsum([len(r[2]) for r in records],dtype=np.int64)]
    lib=core.Library(np.array([r[0] for r in records]),new.astype(np.int32),
                     (buckets%len(adduct_names)).astype(np.int16),ptr,
                     np.concatenate([r[2] for r in records]),np.concatenate([r[3] for r in records]),structs,ad_codes)
    print(f'ANALOG_DONOR_COVERAGE|canonical={len(donor_names)}|indexed={len(keys)}|valid_buckets={len(buckets)}|holdout_overlap=0',flush=True)
    del spectra_by_bucket,records,representative,unique,structures
"""+s[b:]
a=s.index('def features(specs,donors,k):')
b=s.index("print(f'ANALOG_INDEX|",a)
s=s[:a]+"""MAX_EDIT_PATHS=6
MAX_EDIT_PRODUCTS=12
MAX_DONOR_EDITS=24
MAX_QUERY_EDITS=160
FEATURE_CANDIDATES=100

def paired_features(specs,donors):
    # N8 is a prefix of N12. Recompute subset aggregates and ranks, reuse edit and fragment work.
    rows=[]
    identities={}
    attempted=0
    for rank,(donor,score,matches,shift) in enumerate(donors[:12]):
        count=0
        for edit_path in core.edit_paths(shift,.006)[:MAX_EDIT_PATHS]:
            if count>=MAX_DONOR_EDITS or attempted>=MAX_QUERY_EDITS:break
            products=sorted(core.generate(lib.structs.smiles[donor],edit_path))
            cap=min(MAX_EDIT_PRODUCTS,MAX_DONOR_EDITS-count,MAX_QUERY_EDITS-attempted)
            for smiles in products[:cap]:
                count+=1
                attempted+=1
                if smiles not in identities:identities[smiles]=core.ik14(smiles)
                key=identities[smiles]
                if key and key!=lib.structs.ik14[donor]:
                    rows.append((key,smiles,rank,score,matches,int(donor),'/'.join(edit_path),len(edit_path)))
    fields=['ik14','smiles','nb_rank','nb_sc','nb_nm','nb','path','steps']
    c=pd.DataFrame(rows,columns=fields).sort_values(['nb_sc','nb_rank','ik14'],ascending=[False,True,True],kind='stable')
    frag_cache={}
    result={}
    for k in (12,8):
        sub=c.loc[c.nb_rank.lt(k)]
        keep=sub.ik14.drop_duplicates().head(FEATURE_CANDIDATES)
        result[k]=core.features(sub.loc[sub.ik14.isin(keep)],specs,frag_cache=frag_cache) if len(keep) else sub
    return result

"""+s[b:]
change('sorted(pool)[:4000]','sorted(pool)[:3000]')
change("if len(query_ids)!=4000:raise RuntimeError('Could not construct stratified 4,000-query cohort')","if len(query_ids)!=3000:raise RuntimeError('Could not construct stratified 3,000-query cohort')")
a=s.index('    for k in (8,12):\n        for is_blind',s.index('def collect'))
b=s.index('    return result,blind is not None',a)
s=s[:a]+"""    for is_blind,ss,dd in [(False,specs,don),(True,blind,blind_don)]:
        if ss is None:continue
        for k,f in paired_features(ss,dd).items():
            if f.empty:continue
            f['query']=i
            f['fold']=folded
            f['y']=f.ik14.eq(keys[i]).astype(np.int8)
            f['n']=k
            f['blind']=is_blind
            result.append(f[['query','fold','y','n','blind','ik14',*core.FEATS]])
"""+s[b:]
a=s.index('stage=time.monotonic()',s.index('def collect'))
b=s.index('table=pd.concat',a)
s=s[:a]+"""from multiprocessing.connection import wait as wait_connections
from traceback import format_exc

QUERY_TIMEOUT=2.0
QUERY_WORKERS=4
EXTRACTION_BUDGET=2700

def query_worker(conn):
    with conn:
        while True:
            query=conn.recv()
            if query is None:return
            try:
                conn.send((collect(query),None))
            except Exception:
                conn.send((None,format_exc()))

def bounded_queries(ids,deadline):
    pending={}
    all_workers={}
    sequence=iter(ids)
    def start_worker():
        conn,child=ctx.Pipe()
        proc=ctx.Process(target=query_worker,args=(child,),daemon=True)
        proc.start()
        child.close()
        all_workers[conn]=proc
        return conn
    def dispatch(conn):
        query=next(sequence,None)
        if query is not None and time.monotonic()+QUERY_TIMEOUT<=deadline:
            conn.send(query)
            pending[conn]=(query,time.monotonic()+QUERY_TIMEOUT)
    def stop_worker(conn):
        proc=all_workers.pop(conn)
        if proc.is_alive():proc.kill()
        proc.join()
        conn.close()
    try:
        for _ in range(QUERY_WORKERS):dispatch(start_worker())
        while pending:
            delay=max(0,min(t for _,t in pending.values())-time.monotonic())
            ready=set(wait_connections(list(pending),timeout=delay))
            for conn,(query,limit) in list(pending.items()):
                if conn in ready:
                    pending.pop(conn)
                    result,error=conn.recv()
                    if error:raise RuntimeError(f'Query {query} failed:\\n{error}')
                    yield query,result
                    dispatch(conn)
                elif time.monotonic()>=limit:
                    pending.pop(conn)
                    stop_worker(conn)
                    yield query,None
                    dispatch(start_worker())
    finally:
        for conn in list(all_workers):stop_worker(conn)

features15=core.FEATS
stage=time.monotonic()
deadline=min(stage+EXTRACTION_BUDGET,START+SESSION_CAP-600)
records=[]
blind_ids=[]
used=[]
timeout_count=0
nonempty=0
def consume(results):
    global timeout_count,nonempty
    for i,result in results:
        used.append(i)
        if result is None:
            timeout_count+=1
        else:
            rows,paired=result
            records.extend(rows)
            nonempty+=any(not f.blind.iat[0] for f in rows)
            if paired:blind_ids.append(i)
        if len(used)%200==0:
            print(f'ANALOG_PROGRESS|queries={len(used)}|timeout_count={timeout_count}|nonempty={nonempty}',flush=True)

# Spread the probe over the scheduled stratified cohort, then preserve its denominator.
probe_positions=np.linspace(0,len(query_ids)-1,100,dtype=int)
probe_ids=[query_ids[i] for i in probe_positions]
consume(bounded_queries(probe_ids,deadline))
if len(used)!=100:raise RuntimeError('Incomplete 100-query probe')
qps=len(used)/max(time.monotonic()-stage,.001)
cap=min(3000,len(used)+max(0,int((deadline-time.monotonic()-QUERY_TIMEOUT)*qps)))
print(f'ANALOG_V5_PROBE|n=100|qps={qps:.6f}|timeouts={timeout_count}|nonempty_rate={nonempty/100:.6f}|eta_3000_min={3000/qps/60:.3f}',flush=True)
print(f'ANALOG_CAP|queries={cap}|feature_budget_s={EXTRACTION_BUDGET}',flush=True)
probed=set(probe_ids)
remaining=[i for i in query_ids if i not in probed][:cap-100]
consume(bounded_queries(remaining,deadline))
used.sort()
blind_ids.sort()
print(f'ANALOG_V5_EXTRACTION|queries={len(used)}|timeout_count={timeout_count}|nonempty={nonempty}',flush=True)
if not records:raise RuntimeError('All extraction queries yielded zero features')
"""+s[b:]
change("source='M76 v4 competition-only canonical-masked train cache'","source='competition train.parquet, canonical holdout excluded',timeout_count=timeout_count,nonempty_queries=nonempty")
change("""    for k in (8,12):
        f=features(ss,donors,k)
        result[k]=dict(zip(f.ik14,models[k].predict(f[features15]))) if not f.empty else {}""",
"""    for k,f in paired_features(ss,donors).items():
        result[k]=dict(zip(f.ik14,models[k].predict(f[features15]))) if not f.empty else {}""")
cell['source']=s.splitlines(keepends=True)
for i,c in enumerate(nb['cells']):
    if c['cell_type']=='code':
        compile(ast.parse(''.join(c['source'])),f'cell{i}','exec')
path.write_text(json.dumps(nb,indent=1)+'\n')
