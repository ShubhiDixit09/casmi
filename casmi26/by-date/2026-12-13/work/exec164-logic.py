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
