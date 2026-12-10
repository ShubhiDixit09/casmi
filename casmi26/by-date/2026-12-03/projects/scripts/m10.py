import contextlib
import io
import traceback

LOG = sys.stdout


def emit(*parts):
    print('M10|'+'|'.join(map(str,parts)), file=LOG, flush=True)


def evaluate(label, rows, result):
    def rr(rank):
        return 1/rank if 1 <= rank <= 25 else 0.

    def aggregate(ranks):
        n = len(ranks)
        return f'n={n}|mrr={sum(map(rr,ranks))/n:.6f}|top1={ranks.count(1)/n:.6f}' if n else 'n=0|mrr=nan|top1=nan'

    def indexed(rank, order):
        return int(np.flatnonzero(order == rank-1)[0])+1 if 1 <= rank <= len(order) else rank

    def reorder(values, offset=0):
        order = np.arange(len(values))
        valid = np.flatnonzero(np.isfinite(values[offset:])) + offset
        order[valid] = valid[np.argsort(-values[valid],kind='stable')]
        return order

    paired = []
    for i,r in enumerate(rows):
        a = np.asarray(result.get(f'{label}_{i}', []),float)
        b = np.asarray(result.get(f'{label}_{i}_blind', []),float)
        if len(a)==len(b)==len(r['smiles']) and np.isfinite(a).sum()>=2 and np.isfinite(b).sum()>=2:
            ok = np.isfinite(a)
            z = np.zeros(len(a))
            z[ok] = zscore(a[ok])
            paired.append((r['rank'],a,b,z))
    for covered in ([False,True] if label=='UNSEEN_POOL_POS' else [False]):
        group = label+('_TRUTH15' if covered else '')
        rr_all = [r['rank'] for r in rows if not covered or 1 <= r['rank'] <= 15]
        subset = [v for v in paired if not covered or 1 <= v[0] <= 15]
        emit(group,'BASE',aggregate(rr_all),'paired_'+aggregate([v[0] for v in subset]))
        both = [[indexed(r,reorder(v)) for r,a,b,_ in subset for v in [a if j==0 else b]]
                for j in range(2)]
        n = len(subset)
        delta = (sum(map(rr,both[0]))-sum(map(rr,both[1])))/n if n else np.nan
        emit(group,'GLACIER_SOLO',aggregate(both[0]),'BLIND',aggregate(both[1]),f'delta_spec={delta:.6f}')
        lock = []
        for w in (.5,1.):
            ranks = [indexed(r,reorder(np.where(np.isfinite(a),w*z-1.5*np.log(np.arange(1,len(z)+1)),np.nan),1))
                     for r,a,_,z in subset]
            lock.append(f'w={w}:{aggregate(ranks)}')
        emit(group,'R2_15_LOCK1',*lock)
        for tau in (.5,1.,1.5,2.):
            ranks = []
            swaps = good = bad = 0
            for r,a,_,z in subset:
                idx = np.arange(1,min(10,len(a)))
                valid = idx[(z[idx]-z[0]>=tau)&(a[idx]>=.45)] if np.isfinite(a[0]) else []
                if len(valid):
                    j = valid[np.argmax(z[valid])]
                    new = indexed(r,np.r_[j,np.arange(j),np.arange(j+1,len(a))])
                    swaps += 1
                    good += new == 1 and r != 1
                    bad += r == 1 and new != 1
                    r = new
                ranks.append(r)
            emit(group,'DUEL_SWAP',f'tau={tau}',aggregate(ranks),f'swaps={swaps}',f'good_swaps={good}',f'bad_swaps={bad}')


def run():
    global bank
    pfile = next(p for p in root.rglob('pool_meta.parquet') if 'casmi26-v2-pool' in p.parts)
    pool = pd.read_parquet(pfile,columns=['key','src','mass','smiles'])
    mass = pool.mass.to_numpy()
    assert np.all(mass[:-1]<=mass[1:])
    packed = np.load(pfile.with_name('pool_fp.npy'),mmap_mode='r')
    st = pd.read_parquet(pfile.with_name('train_structs.parquet'),columns=['inchikey14','key','smiles'])
    keymap = dict(zip(st.inchikey14,st.key))
    excluded = set(pool.loc[pool.src.ge(2),'key'])
    labels = pd.read_parquet(parquet,columns=['inchikey14','ingest_lib']).drop_duplicates()
    other = set(labels.loc[labels.ingest_lib.ne('enveda-180'),'inchikey14'])
    only = set(labels.loc[labels.ingest_lib.eq('enveda-180'),'inchikey14'].dropna())-other
    keys = [k for k in sorted(only) if k in keymap and keymap[k] not in excluded and k not in excluded]
    rng = np.random.default_rng(10026)
    keys = rng.permutation(keys).tolist()
    panel_train = pd.read_parquet(parquet,columns=cols,filters=[('ingest_lib','=','enveda-np-examples'),('adduct','=','[M+H]+')])
    panel_spectra = {keymap.get(r.inchikey14,r.inchikey14):_gl_spec(r) for r in panel_train.itertuples(index=False)}
    pc = pd.read_parquet(next(p for p in root.rglob('main_candidates.parquet') if 'panel-benchmark' in str(p)))
    panel = []
    smiles_by_key = dict(zip(st.inchikey14,st.smiles))
    smiles_by_key.update(zip(pool.key,pool.smiles))
    panel_missing = 0
    for key,g in pc[pc.scenario.eq('structure_in_pool_no_reference')].groupby('molecule'):
        spec = panel_spectra.get(key)
        if spec is None:
            continue
        g = g.sort_values('rank')
        top = g[g['rank']<=15]
        candidates = top.candidate_key.map(smiles_by_key)
        if candidates.isna().any() or not len(candidates):
            panel_missing += 1
        hit = g.loc[g.candidate_key.eq(key),'rank']
        panel.append(dict(smiles=candidates.where(candidates.notna(),None).tolist(),
                          spec=spec,rank=int(hit.iloc[0]) if len(hit) else 26))
    sample = pd.read_parquet(parquet,columns=cols,filters=[('ingest_lib','=','enveda-180'),
                            ('adduct','=','[M+H]+'),('inchikey14','in',keys[:2000])])
    groups = {k:g for k,g in sample.groupby('inchikey14',sort=False)}
    pending = []
    for k in keys[:2000]:
        if k not in groups:
            continue
        r = next(groups[k].itertuples(index=False))
        spec = _gl_spec(r)
        if spec is None:
            continue
        target = spec['prec']-1.007276
        lo, hi = np.searchsorted(mass,[target*(1-10e-6),target*(1+10e-6)])
        ce = float(np.mean(spec['ce_ev'])) if spec['ce_ev'] else np.nan
        pending.append((k,spec,int(lo),int(hi),item(spec['mz'],spec['it'],spec['prec'],ce,1)))
        if len(pending)==100:
            break
    logits = bank.logits_el([entry[-1] for entry in pending])[0]
    unseen = []
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1,user_api='blas'):
        for (key,spec,lo,hi,_), vec in zip(pending,logits):
            fp = np.unpackbits(packed[lo:hi],axis=1)[:,:len(bits)]
            order = np.argsort(-(fp@vec),kind='stable')[:25]
            ids = lo+order
            hit = np.flatnonzero(pool.key.iloc[ids].to_numpy()==keymap[key])
            unseen.append(dict(smiles=pool.smiles.iloc[ids[:15]].tolist(),spec=spec,rank=int(hit[0])+1 if len(hit) else 26))
    del bank
    torch.cuda.empty_cache()
    emit('COHORTS',f'panel={len(panel)}',f'panel_unmapped={panel_missing}',f'unseen={len(unseen)}','external_overlap=unverified')
    cohorts = dict(PANEL_POS=panel,UNSEEN_POOL_POS=unseen)
    request = {}
    for i in range(max(map(len,cohorts.values()))):
        for name,rows in cohorts.items():
            if i>=len(rows) or not rows[i]['smiles']:
                continue
            r = rows[i]
            mid = f'{name}_{i}'
            request[mid] = dict(smiles=r['smiles'],spectra=[r['spec']])
            request[mid+'_blind'] = dict(smiles=r['smiles'],spectra=[rows[(i+1)%len(rows)]['spec']])
    result, seconds, digest = score(request,max(1,275-(time.monotonic()-started)),pinned=False)
    for name,rows in cohorts.items():
        evaluate(name,rows,result)
    n = sum(v is not None for scores in result.values() for v in scores)
    emit('SPEED',f'candidates={n}',f'ms_per_candidate={1000*seconds/max(n,1):.3f}',f'ckpt_sha256={digest}')


try:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        exec(PREP,globals())
        run()
except Exception as exc:
    emit('ERROR',type(exc).__name__,str(exc).replace('\n',' ')[:180])
    for f in traceback.extract_tb(exc.__traceback__)[-2:]:
        emit('TB',f.name,f.lineno,f.line)
finally:
    emit('RUNTIME',f'{time.monotonic()-started:.2f}s')
