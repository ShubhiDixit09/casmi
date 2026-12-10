import multiprocessing as mp
import threading
from collections import Counter
from rdkit.Chem import rdMolDescriptors

index_started=time.monotonic()
INDEX_CAP=1500
def index_timeout(*_):
    print('ANALOG_INDEX_ERROR|reason=deadline|cap_s=1500',flush=True)
    raise TimeoutError('Analog index exceeded the 25-minute deadline')
signal.signal(signal.SIGALRM,index_timeout)
signal.alarm(INDEX_CAP)
progress=['bootstrap',0,0]
stop=threading.Event()
def report():
    stage,done,total=progress
    print(f'ANALOG_INDEX_PROGRESS|stage={stage}|done={done}|total={total}|elapsed_s={time.monotonic()-index_started:.2f}',flush=True)
def tick(stage,done,total):
    prev,n,_=progress
    progress[:]=[stage,int(done),int(total)]
    if stage!=prev or done//25000!=n//25000:report()
def heartbeat():
    while not stop.wait(30):report()
def canonical_record(s):
    key=core.ik14(s)
    if key is None:return s,None,np.nan
    mol=core.Chem.MolFromSmiles(s)
    return s,key,float(rdMolDescriptors.CalcExactMolWt(mol))

source=pq.ParquetFile(cache/'train.parquet')
total=source.metadata.num_rows
indexes=['inchikey14','normalized_smiles','adduct']
available=getattr(os,'process_cpu_count',os.cpu_count)() or 1
ctx=mp.get_context('fork')
pool=ctx.Pool(processes=available)
monitor=threading.Thread(target=heartbeat,daemon=True)
monitor.start()
try:
    tick('deduplicate',0,total)
    raw_keys={}
    unique=set()
    scanned=0
    for batch in source.iter_batches(columns=indexes,batch_size=65536):
        f=batch.to_pandas().drop_duplicates()
        keep=f.adduct.isin(core.ADDUCT_MASS)&f.inchikey14.notna()&~f.inchikey14.isin(aliases)
        f=f.loc[keep]
        for key in f.inchikey14.unique():
            if key not in raw_keys:raw_keys[key]=hash_key(key)%5==0
        unique.update(x for x in f.loc[f.inchikey14.map(raw_keys).eq(True),'normalized_smiles'] if isinstance(x,str))
        scanned+=batch.num_rows
        tick('deduplicate',scanned,total)
    structures={}
    tick('canonicalize',0,len(unique))
    for i,(sm,key,mass) in enumerate(pool.imap_unordered(canonical_record,sorted(unique),chunksize=32),1):
        if key and key not in aliases and np.isfinite(mass):structures[sm]=(key,mass)
        tick('canonicalize',i,len(unique))
    pool.close()
    pool.join()
    lookup={sm:k for sm,(k,_) in structures.items()}
    representative={}
    for sm in sorted(structures):
        k,mass=structures[sm]
        representative.setdefault(k,(sm,mass))
    ad_codes={name:i for i,name in enumerate(core.ADDUCT_MASS)}
    count=Counter()
    origin={}
    batches=[]
    mz_chunks=[]
    it_chunks=[]
    length_chunks=[]
    scanned=0
    tick('spectra_top30',0,total)
    for batch in source.iter_batches(columns=columns,batch_size=32768):
        f=batch.to_pandas()
        scanned+=batch.num_rows
        use=f.adduct.isin(ad_codes)&f.inchikey14.map(raw_keys).eq(True)&~f.inchikey14.isin(aliases)
        f=f.loc[use].copy()
        f['key']=f.normalized_smiles.map(lookup)
        f=f.loc[f.key.notna()&f.precursor_mz.notna()]
        if f.empty:
            tick('spectra_top30',scanned,total)
            continue
        # Bound the peak workload before materializing the ragged arrays.
        grouped=f.groupby(['key','adduct'],sort=False)
        sizes=grouped.size()
        previous=np.fromiter((count[k] for k in zip(f.key,f.adduct)),dtype=np.int64,count=len(f))
        take=(grouped.cumcount().to_numpy()+previous)<2
        count.update(sizes.to_dict())
        f=f.loc[take].reset_index(drop=True)
        if f.empty:
            tick('spectra_top30',scanned,total)
            continue
        lens=f.ms2_mzs.map(len).to_numpy(dtype=np.int32)
        if not np.array_equal(lens,f.ms2_normalized_intensities.map(len).to_numpy()):raise RuntimeError('Peak arrays are misaligned')
        mz=np.concatenate(f.ms2_mzs.to_list()).astype(np.float32,copy=False)
        it=np.concatenate(f.ms2_normalized_intensities.to_list()).astype(np.float32,copy=False)
        pos=np.repeat(np.arange(len(f),dtype=np.int32),lens)
        prec=f.precursor_mz.to_numpy(dtype=np.float64)
        ok=np.isfinite(mz)&np.isfinite(it)&(mz>0)&(it>0)&(mz<prec[pos]-.5)
        mz,it,pos=mz[ok],it[ok],pos[ok]
        order=np.lexsort((-it,pos))
        mz,it,pos=mz[order],it[order],pos[order]
        lengths=np.bincount(pos,minlength=len(f))
        starts=np.cumsum(lengths)-lengths
        sel=(np.arange(len(pos))-starts[pos]<core.TOPK)&(lengths[pos]>=3)
        mz,it,pos=mz[sel],np.sqrt(it[sel]),pos[sel]
        if not len(pos):
            tick('spectra_top30',scanned,total)
            continue
        order=np.lexsort((mz,pos))
        mz,it,pos=mz[order],it[order],pos[order]
        norms=np.sqrt(np.bincount(pos,weights=it*it,minlength=len(f)))
        it=(it/norms[pos]).astype(np.float32,copy=False)
        lengths=np.bincount(pos,minlength=len(f))
        chosen=f.loc[lengths>=3,['key','adduct','precursor_mz','ingest_lib']].copy()
        batches.append(chosen)
        mz_chunks.append(mz)
        it_chunks.append(it)
        length_chunks.append(lengths[lengths>=3])
        tick('spectra_top30',scanned,total)
    if not batches:raise RuntimeError('No eligible donor spectra')
    meta=pd.concat(batches,ignore_index=True)
    keys=meta.key.drop_duplicates().to_numpy()
    if set(keys)&aliases:raise RuntimeError('Holdout overlap after index build')
    structs=pd.DataFrame([(k,*representative[k]) for k in keys],columns=['ik14','smiles','mass'])
    origin=dict(zip(meta.key,meta.ingest_lib.astype(str)))
    ptr=np.concatenate(([0],np.cumsum(np.concatenate(length_chunks),dtype=np.int64)))
    lib=core.Library(meta.precursor_mz.to_numpy(),pd.Categorical(meta.key,categories=keys).codes.astype(np.int32),
                     meta.adduct.map(ad_codes).to_numpy(dtype=np.int16),ptr,
                     np.concatenate(mz_chunks),np.concatenate(it_chunks),structs,ad_codes)
    del batches,mz_chunks,it_chunks,length_chunks,meta,representative,unique,raw_keys,structures,lookup
    tick('mass_bins',0,len(lib.prec))

