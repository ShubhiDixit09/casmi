from functools import lru_cache

locate = found
zscore = lambda v: (v-v.mean())/max(float(v.std()), 1e-7)
RNG = np.random.default_rng(41027)
V3_SHA = '4e77c66a952909638d0d514eccde2a4819623c2557257d4d80d4c7d6b307005a'
RUN_GATE_A = False
ICE_BUDGET_S = 480
GLACIER_BUDGET_S = 480


def rr(keys, truth, order):
    return next((1/(j+1) for j,i in enumerate(order[:25]) if keys[i] == truth), 0.)


def report(prefix, cohort, arm, values, **fields):
    v = np.asarray(values)
    assert len(v)
    delta = v[:,1]-v[:,0]
    lo, hi = np.quantile(delta[RNG.integers(len(v), size=(1000,len(v)))].mean(1), [.025,.975])
    extra = ''.join(f'|{k}={value}' for k,value in fields.items())
    print(f'{prefix}|cohort={cohort}|arm={arm}|n={len(v)}|base={v[:,0].mean():.6f}'
          f'|mrr25={v[:,1].mean():.6f}|boot95_lo={lo:.6f}|boot95_hi={hi:.6f}'
          f'|blind={v[:,2].mean():.6f}|rescues={(delta>0).sum()}|damages={(delta<0).sum()}{extra}', flush=True)


REFERENCE_FIELDS = ['inchikey14','adduct','precursor_mz','base_peak_intensity']


def read_query_and_reference_rows(train, columns, metadata, query_ids, holdout_ids, seen_ids):
    query_meta = metadata[metadata.inchikey14.isin(query_ids)]
    library = metadata[~metadata.inchikey14.isin(holdout_ids)].dropna(subset=REFERENCE_FIELDS)
    reference_keys = set()
    for adduct, queries in query_meta.groupby('adduct'):
        candidates = library[library.adduct==adduct].sort_values('precursor_mz')
        axis = candidates.precursor_mz.to_numpy()
        for center in queries.precursor_mz.dropna().unique():
            lo, hi = np.searchsorted(axis,[center*(1-1e-5),center*(1+1e-5)])
            top = candidates.iloc[lo:hi].nlargest(8,'base_peak_intensity')
            reference_keys.update(top[REFERENCE_FIELDS].itertuples(index=False,name=None))
    wanted = set(query_ids) | set(seen_ids) | {key[0] for key in reference_keys}
    frame = pd.read_parquet(train, columns=columns, filters=[('inchikey14','in',sorted(wanted))])
    reference_mask = [key in reference_keys for key in frame[REFERENCE_FIELDS].itertuples(index=False,name=None)]
    references = frame.loc[reference_mask]
    assert not references.inchikey14.isin(holdout_ids).any()
    return frame[frame.inchikey14.isin(set(query_ids)|set(seen_ids))], references


def main():
    global features, torch
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    wheel = next(p for p in ROOT.rglob('rdkit-2026.3.3-*.whl') if tag in p.name)
    subprocess.run([sys.executable,'-m','pip','install','-q','--no-index','--no-deps',str(wheel)],check=True)
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    import torch
    import importlib.util
    assert torch.cuda.device_count() == 2
    v80 = found('model.py','casmi_spectrum_model_ours_v80').parent
    v3 = found('model.py','casmi26-simnp-scorer-450k-v3','simnp_scorer_bundle').parent
    assert sha(v3/'final_model.pt') == V3_SHA

    def module(path, name):
        spec = importlib.util.spec_from_file_location(name,path)
        obj = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(obj)
        return obj

    features = module(v80/'features.py','m41_features')
    assert sha(v80/'features.py') == sha(v3/'features.py')
    source = found('fpnet.py',ASSETS,'casmi26-v3-models')
    sys.path.insert(0,str(source.parent.parent))
    from casmi import chem
    train = found('train.parquet','enveda-CASMI26-molecule-id-mass-spectra')
    pool = found('pool_meta.parquet',ASSETS,'casmi26-v2-pool')
    fold = found('fpnet_fold0.pt','casmi26-fold-safe-fpnet')
    use = evaluation_setup(train, SPLIT, fold, pool, build_vt=RUN_GATE_A)
    assert len(use)==338
    if RUN_GATE_A:
        assert len(VT_SHORTLISTS)==238
    truth = {row.key:(chem.score_key(row.smiles),row.smiles) for row in use}
    held = set(SPLIT['np_examples']) | set(SPLIT['coconut'])
    catalog = pd.read_parquet(pool,columns=['key','smiles','mass']).sort_values('mass')
    mass = catalog.mass.to_numpy()
    cols = ['inchikey14','normalized_smiles','ingest_lib','adduct','precursor_mz','ms2_mzs',
            'ms2_normalized_intensities','collision_energy_ev','ionization_mode','base_peak_intensity']
    seen_ids = []
    reference_rows = pd.DataFrame(columns=REFERENCE_FIELDS)
    if RUN_GATE_A:
        metadata = pd.read_parquet(train,columns=REFERENCE_FIELDS)
        eligible = metadata[metadata.adduct.isin({'[M+H]+','[M-H]-'}) & ~metadata.inchikey14.isin(held)]
        counts = eligible.groupby('inchikey14').size()
        seen_ids = RNG.choice(np.asarray(sorted(counts[counts>=3].index)),900,replace=False)
        frame, reference_rows = read_query_and_reference_rows(train,cols,metadata,truth,held,seen_ids)
    else:
        frame = pd.read_parquet(train,columns=cols,filters=[('inchikey14','in',sorted(truth))])
    groups = {k:g.sort_values('base_peak_intensity',ascending=False,kind='stable')
              for k,g in frame.groupby('inchikey14')}
    references = {}
    for ad, g in reference_rows.groupby('adduct'):
        ordered = g.sort_values('precursor_mz')
        references[ad] = ordered.precursor_mz.to_numpy(), list(ordered.itertuples(index=False))

    @lru_cache(maxsize=45000)
    def info(s):
        try:
            m = Chem.MolFromSmiles(s)
            key = chem.score_key(s)
            if m is not None and key:
                return key, features.structure(s)[-1], rdMolDescriptors.CalcMolFormula(m)
        except ValueError:
            pass
        return None

    def shortlist(center, true_smi, same_formula=False):
        ti = info(true_smi)
        lo, hi = np.searchsorted(mass,[center*(1-1e-5),center*(1+1e-5)])
        subset = catalog.iloc[lo:hi]
        chosen = {}
        for i in np.argsort(abs(subset.mass.to_numpy()-center),kind='stable'):
            s = subset.smiles.iloc[i]
            data = info(s)
            if data and (not same_formula or data[2]==ti[2]):
                chosen.setdefault(data[0],s)
            if len(chosen)==25:
                break
        return list(chosen.values())

    models = []
    for i,bundle in enumerate((v80,v3) if RUN_GATE_A else (v80,)):
        cfg = json.loads((bundle/'config_used.json').read_text())
        model = module(bundle/'model.py',f'm41_model_{i}').SpectrumCandidateModel(cfg)
        state = torch.load(bundle/'final_model.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(state['state_dict'],strict=True)
        device = f'cuda:{i}'
        models.append((model.to(device).eval(),cfg,device))

    def records(g):
        result = []
        for r in g.itertuples(index=False):
            if not np.isfinite(r.precursor_mz):
                continue
            try:
                x,n = features.peaks(r.ms2_mzs,r.ms2_normalized_intensities,r.precursor_mz,96)
            except ValueError:
                continue
            if n >= 3:
                meta,ad = features.metadata(r.precursor_mz,r.adduct,r.ionization_mode,r.collision_energy_ev)
                result.append((x,n,meta,ad))
        return result

    def scores(rows, fps):
        out = []
        with torch.inference_mode():
            for model,cfg,dev in models:
                xs,ns,ms,ads = zip(*rows)
                T = lambda x,d: torch.as_tensor(np.asarray(x),dtype=d,device=dev)
                f = T(fps,torch.float32)
                m = model.encode_molecules(f)
                parts = []
                for i in range(0,len(rows),128):
                    j = i+128
                    z,p = model.encode_spectra(T(xs[i:j],torch.float32),T(ns[i:j],torch.long),
                                               T(ms[i:j],torch.float32),T(ads[i:j],torch.long))
                    parts.append((z@m.T/cfg['temperature']+cfg['fp_score_weight']*(p@f.T)/2048).cpu().numpy())
                out.append(np.concatenate(parts).mean(0))
        return out

    def similarity(q, r):
        return cosine((0,None,peaks(q)),(0,None,peaks(r)))[0]

    def direct_library(g):
        scores = []
        for q in g.itertuples(index=False):
            axis, refs = references.get(q.adduct,(np.array([]),[]))
            m = q.precursor_mz
            if not np.isfinite(m):
                continue
            lo, hi = np.searchsorted(axis,[m*(1-1e-5),m*(1+1e-5)])
            scores.extend(similarity(q,r) for r in refs[lo:hi])
        return max(scores,default=0.)

    cohorts = {'SEEN_PROXY': [], 'UNSEEN_PROXY': [], 'NP_VT15': []} if RUN_GATE_A else {}
    physics = []
    for k in [*truth,*seen_ids]:
        g = groups[k]
        seen = k not in truth
        if seen and len(cohorts['SEEN_PROXY'])==200:
            continue
        if seen:
            scans_in = list(g.itertuples(index=False))
            reference = scans_in[0]
            direct = max((similarity(r,reference) for r in scans_in[1:]
                          if r.adduct==reference.adduct),default=0.)
            if direct < .80:
                continue
            g = g.iloc[1:]
        else:
            direct = direct_library(g) if RUN_GATE_A else 0.
        scans = records(g)
        if not scans or (seen and len(scans)<2):
            continue
        ts = truth[k][1] if not seen else g.normalized_smiles.iloc[0]
        ti = info(ts)
        if ti is None:
            continue
        offsets = {'[M+H]+':1.007276,'[M-H]-':-1.007276,'[M+NH4]+':18.033823,
                   '[M-H2O+H]+':-17.003289,'[M+Na]+':22.989218}
        masses = [r.precursor_mz-offsets[r.adduct] for r in g.itertuples(index=False)
                  if r.adduct in offsets and np.isfinite(r.precursor_mz)]
        if not masses:
            continue
        center = float(masses[0])
        if RUN_GATE_A:
            candidates = shortlist(center,ts)
            cohorts['SEEN_PROXY' if seen else 'UNSEEN_PROXY'].append((k,scans,ti[0],candidates,direct))
            if k in VT_SHORTLISTS:
                cohorts['NP_VT15'].append((k,scans,ti[0],VT_SHORTLISTS[k],direct))
        if not seen:
            pos = [as_spec(r) for r in g.itertuples(index=False)
                   if r.adduct in POS-{'[M+Na]+'} and np.isfinite(r.precursor_mz)]
            pos = [s for s in pos if len(s['mz'])>=3]
            if not pos:
                continue
            isomers = shortlist(center,ts,same_formula=True)
            if len(isomers)>=3 and ti[0] in [info(s)[0] for s in isomers]:
                z = scores(scans,[info(s)[1] for s in isomers])[0]
                isomers = [isomers[i] for i in np.argsort(-z,kind='stable')]
                physics.append(dict(id=f'h{len(physics)}',truth=ti[0],smiles=isomers,
                                    keys=[info(s)[0] for s in isomers],groups=[list(range(len(isomers)))],
                                    spectra=pos[:3]))
    for label,queries in cohorts.items():
        expected = dict(SEEN_PROXY=200,UNSEEN_PROXY=338,NP_VT15=238)[label]
        assert len(queries)==expected,(label,len(queries),expected)
        arms = {'v80_only':0.,'L2_replacement':.8,'additive_020':.2,'additive_030':.3,
                'unseen_gated':0. if label=='SEEN_PROXY' else .5}
        values = {name:[] for name in arms}
        perm = np.roll(RNG.permutation(len(queries)),1)
        perm = dict(zip(np.roll(perm,-1),perm))
        for i,(_,scans,truth_key,ss,direct) in enumerate(queries):
            valid = [info(s) for s in ss if info(s) is not None]
            if not valid:
                for sums in values.values():
                    sums.append((0.,0.,0.))
                continue
            keys, fps, _ = zip(*valid)
            a,b = map(zscore,scores(scans,fps))
            aa,bb = map(zscore,scores(queries[perm[i]][1],fps))
            rank = lambda v: np.argsort(-v,kind='stable')
            base = rr(keys,truth_key,rank(a))
            for arm,w in arms.items():
                if arm=='unseen_gated' and direct>=.80:
                    w = 0.
                values[arm].append((base,rr(keys,truth_key,rank((1-w)*a+w*b)),
                                    rr(keys,truth_key,rank((1-w)*aa+w*bb))))
        for arm,v in values.items():
            report('M41_SCORER',label,arm,v,multi=sum(len(q[1])>1 for q in queries),
                   strong_direct=sum(q[4]>=.80 for q in queries))
    models.clear()
    del model
    torch.cuda.empty_cache()

    ir = found('ice_runner.py',ASSETS,'casmi26-iceberg')
    gr = found('gl_runner.py',ASSETS,'casmi26-glacier')
    ice,gl = ir.parent,gr.parent
    check_checkpoints(ice,['ckpt/gen.pt','ckpt/inten.pt'])
    assert sha(gl/'ckpt/glacier.pt')==GL_SHA
    site = '/kaggle/working/ice_site'
    _claw_preseed_site(str(ice),site)
    sys.path.insert(0,str(ice))
    import fuse as ice_fuse
    req = {'ice':[],'gl':[]}
    assert len(physics)>1,'No hard same-formula cohort'
    for i,row in enumerate(physics):
        donor = physics[(i+1)%len(physics)]['spectra']
        for suffix,ss in [('',row['spectra']),('_blind',donor)]:
            for kind,spec in [('ice',[s for s in ss if s['adduct']=='[M+H]+'] or gl_input(ss)),
                              ('gl',gl_input(ss))]:
                if spec:
                    req[kind].append(dict(mid=row['id']+suffix,cands=row['smiles'],spectra=spec))
    print(f'M41_H1N1|REQUESTS|cohort={len(physics)}|ice={len(req["ice"])}|glacier={len(req["gl"])}'
          f'|ice_budget_s={ICE_BUDGET_S}|glacier_budget_s={GLACIER_BUDGET_S}',flush=True)
    a = ice_fuse.run_ice(str(ice),req['ice'],workdir=str(WORK/'ice_work'),device='cuda',
                        budget_s=ICE_BUDGET_S,site=site,grace_s=30,extra_args=['--any-rdkit'])
    b,_ = launch_model('gl',gl,gr,req['gl'],site,ice/'wheels',GLACIER_BUDGET_S)
    a = a or {}
    def covered(row):
        for suffix in ('','_blind'):
            maps = [model.get(row['id']+suffix,{}) for model in (a,b)]
            if sum(all(isinstance(m.get(s),(int,float)) and math.isfinite(m[s])
                       for m in maps) for s in row['smiles']) < 2:
                return False
        return True

    paired = [r for r in physics if covered(r)]
    assert paired,'Zero paired physics coverage'
    for lock in [0,1]:
        for w in [.15,.25,.35]:
            values = []
            for r in paired:
                ranks = [same_formula_isomer_rerank(r,a[r['id']+s],b[r['id']+s],w,lock)
                         for s in ['', '_blind']]
                values.append([rr(r['keys'],r['truth'],path)
                               for path in [range(len(r['keys'])),*ranks]])
            report('M41_H1N1','UNSEEN_SAME_FORMULA',f'w{w:.2f}_lock{lock}',values,
                   available=len(physics))


main()
