from functools import lru_cache

START = time.monotonic()
LIMIT = START+260
A = '[M-H]-'


def emit(*fields):
    print('M23|'+'|'.join(map(str,fields)),flush=True)


def setup():
    global predictor,chem,fpnet,QUERIES,POOL,PK,PS,PM,KEYMAP,ROOT,MODES
    ROOT = root
    MODES = ('structure_removed_from_pool','structure_in_pool_no_reference')
    predictor = FioraSpectrumPredictor(state.parent,'cuda:0')
    predictor.model.load_state_dict(torch.load(best,map_location='cpu',weights_only=True),strict=True)
    predictor.model.eval()
    code = next(p for p in root.rglob('fpnet.py') if 'casmi26-v3-models' in p.parts)
    sys.path.insert(0,str(code.parent.parent))
    from casmi import chem,fpnet
    source = next(p for p in root.rglob('train.parquet') if 'mass-spectra' in str(p).lower())
    POOL = next(p for p in root.rglob('pool_meta.parquet') if 'casmi26-v2-pool' in p.parts)
    p = pd.read_parquet(POOL,columns=['key','smiles','mass'])
    PK,PS,PM = p.key.to_numpy(),p.smiles.to_numpy(),p.mass.to_numpy()
    st = pd.read_parquet(POOL.with_name('train_structs.parquet'),columns=['inchikey14','key'])
    KEYMAP = dict(zip(st.inchikey14,st.key))
    split = json.loads(next(root.rglob('val_split_v2.json')).read_text())
    npkeys = set(split['np_examples'])
    cols = ['inchikey14','normalized_smiles','adduct','precursor_mz','ms2_mzs','ms2_normalized_intensities','collision_energy_ev']
    f = pd.read_parquet(source,columns=cols,filters=[('ingest_lib','=','enveda-np-examples'),('adduct','=',A)])
    by = {}
    for r in f.itertuples(index=False):
        if r.inchikey14 in npkeys and r.inchikey14 not in by and len(r.ms2_mzs)>=3 and np.isfinite(r.precursor_mz):
            by[r.inchikey14] = r
    panelkeys = np.load(best.with_name('m21_gate_keys.npz'))['PANEL_NEG'].tolist()
    assert len(panelkeys)==52
    QUERIES = [(k,) for k in panelkeys]
    _,missing = panel_lists()
    cohorts = {}
    for label,mode in [('PANEL_NEG_INPOOL',MODES[1]),('PANEL_NEG_REMOVED',MODES[0])]:
        rows=[]
        for k,ls in zip(panelkeys,LISTS[mode]):
            assert k in by,k
            ids = {k,KEYMAP[k]}
            rank = next((i for i,v in enumerate(ls) if v in ids),-1)
            rows.append(dict(r=by[k],smiles=[STRUCT[v][0] if v in STRUCT else None for v in ls],
                             base=-1.5*np.log(np.arange(1,len(ls)+1)),truth=rank))
        cohorts[label] = rows
    fold = next(root.rglob('fpnet_fold0.pt'))
    bank = fpnet.ModelBank([str(code.parent.parent.parent/x) for x in ('fpnet_0.pt','fpnet_1.pt')]+[str(fold)],device='cuda')
    vt = next(p.parent for p in root.rglob('vt_mass.npy') if 'casmi26-vt0' in p.parts)
    vm,off,data = [np.load(vt/f'vt_{n}.npy',mmap_mode='r') for n in ('mass','off','smiles')]
    bits = np.load(POOL.with_name('fp_bits.npy'))
    prior = np.load(next(root.rglob('vt_lp_e1.npy')),mmap_mode='r')
    rows = []
    order = np.random.default_rng(9026).permutation(sorted(by))
    items = []
    for k in order:
        r=by[k]
        mz,it = fpnet.prep_peaks(r.ms2_mzs,r.ms2_normalized_intensities,r.precursor_mz)
        ce = energies(r)[0]
        items.append(dict(mz=mz,it=it,prec=r.precursor_mz,adduct_ix=chem.adduct_index(A),ce=ce,
                          ce_known=float(len(energies(r))==1),n_merged=1,mode=-1.))
    logits = 1.5*np.concatenate([bank.logits_el(items[i:i+48])[0] for i in range(0,len(items),48)])
    for k,z in zip(order,logits):
        if time.monotonic()>=START+105:
            break
        r = by[k]
        m = r.precursor_mz+1.007276
        lo,hi = np.searchsorted(vm,[m*(1-5e-6),m*(1+5e-6)])
        pp = np.asarray(prior[lo:hi],np.float64)
        pp[~np.isfinite(pp)]=0.
        t = str(r.normalized_smiles)
        f = chem.raw_fingerprint(t)
        if f is None:
            continue
        sm,fp,ps,seen = [t],[f[bits]],[0.],{KEYMAP[k],k,chem.score_key(t)}
        for j in np.argsort(-pp,kind='stable')[:64]:
            ix = lo+j
            s = bytes(data[int(off[ix]):int(off[ix+1])]).decode('ascii')
            f = chem.raw_fingerprint(s)
            if f is not None:
                sm.append(s); fp.append(f[bits]); ps.append(pp[j])
        if len(sm)<25:
            continue
        scores = zn(np.asarray(fp)@z)+.25*np.asarray(ps)
        ids = [0]
        for j in np.argsort(-scores[1:],kind='stable')+1:
            sk = chem.score_key(sm[j])
            if sk and sk not in seen:
                seen.add(sk)
                ids.append(j)
            if len(ids)==25:
                break
        if len(ids)<25:
            continue
        rows.append(dict(r=r,smiles=[sm[j] for j in ids],base=scores[ids],truth=0))
        if len(rows)==56:
            break
    del bank
    torch.cuda.empty_cache()
    cohorts['VT_NEG_56']=rows
    emit('COVERAGE',*(f'{k}={len(v)}' for k,v in cohorts.items()),f'panel_unknown_keys={missing}','vt_prior_shortlist=64')
    return cohorts


def zn(x):
    return (x-x.mean())/max(x.std(),1e-8)


def energies(r):
    a = np.asarray(r.collision_energy_ev if r.collision_energy_ev is not None else [],float).reshape(-1)
    a = a[np.isfinite(a)&(a>1)&(a<=100)]
    return [float(a.mean())] if len(a) else [20.,40.]


@lru_cache(maxsize=768)
def spectrum(smiles,ce):
    try:
        return predictor.predict(smiles,A,ce)
    except (RuntimeError,ValueError,TypeError,AttributeError,IndexError,KeyError):
        return None


def observed(r):
    return r.ms2_mzs,r.ms2_normalized_intensities


def paired(row,blind):
    own,other=[],[]
    for s in row['smiles']:
        preds = [spectrum(s,e) for e in energies(row['r'])] if s else []
        preds = [p for p in preds if p is not None]
        own.append(np.mean([score_pair(observed(row['r']),p)[0] for p in preds]) if preds else np.nan)
        other.append(np.mean([score_pair(observed(blind['r']),p)[0] for p in preds]) if preds else np.nan)
    return np.array(own),np.array(other)


def rank(row,score=None,w=0.,lock=False):
    j = row['truth']
    if j<0:
        return 26
    base = row['base']
    order = np.argsort(-base,kind='stable')
    if score is not None:
        allowed = np.flatnonzero(np.isfinite(score[order]))
        if lock:
            allowed = allowed[allowed>0]
        if len(allowed)>1:
            slots = order[allowed]
            blend = base[slots]+w*zn(score[slots])
            order[allowed] = slots[np.argsort(-blend,kind='stable')]
    return int(np.flatnonzero(order==j)[0])+1


def audit(cohorts):
    paired_rows = {k:[] for k in cohorts}
    for j in range(max(map(len,cohorts.values()))):
        for name,rows in cohorts.items():
            if j>=len(rows) or time.monotonic()>=LIMIT:
                continue
            t = time.perf_counter()
            row = rows[j]
            s,blind = paired(row,rows[(j+1)%len(rows)])
            paired_rows[name].append((row,s,blind,time.perf_counter()-t))
    rr = lambda r:1/r if r<=25 else 0.
    for name,rows in paired_rows.items():
        vt = name=='VT_NEG_56'
        delay = np.mean([r[3] for r in rows])*1000 if rows else np.nan
        for lock in ([True,False] if vt else [True]):
            for w in ((.10,.20,.35) if vt else (.15,.25,.40)):
                vals = np.array([(rank(r),rank(r,s,w,lock),rank(r,b,w,lock)) for r,s,b,_ in rows]).reshape(-1,3)
                m = [np.mean([rr(x) for x in v]) if len(v) else np.nan for v in vals.T]
                emit('RERANK',f'cohort={name}',f'n={len(rows)}/{len(cohorts[name])}',f'lock1={int(lock)}',f'w={w:.2f}',
                     f'base_mrr={m[0]:.6f}',f'mrr={m[1]:.6f}',f'rescues={np.count_nonzero(vals[:,1]<vals[:,0])}',
                     f'damages={np.count_nonzero(vals[:,1]>vals[:,0])}',f'blind_mrr={m[2]:.6f}',
                     f'ms_per_mol_25cands={delay:.3f}' if vt else 'unscored_slots=locked')


with torch.no_grad():
    audit(setup())
emit('RUNTIME',f'{time.monotonic()-START:.2f}s')
