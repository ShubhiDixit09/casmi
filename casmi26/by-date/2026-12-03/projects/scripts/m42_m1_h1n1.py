def overlay(session_start, rerun):
    import gc
    from functools import lru_cache
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    global DEADLINE
    start = time.monotonic()
    elapsed = time.time()-session_start
    if elapsed > 8.4*3600:
        print('[h1n1-pos] skipped: session elapsed >8.4h',flush=True)
        return
    DEADLINE = start+min(1500,8.85*3600-elapsed)
    ice = found('ice_runner.py',ASSETS,'casmi26-iceberg').parent
    gr = found('gl_runner.py',ASSETS,'casmi26-glacier')
    gl = gr.parent
    check_checkpoints(ice,['ckpt/gen.pt','ckpt/inten.pt'])
    if sha(gl/'ckpt/glacier.pt') != GL_SHA:
        raise RuntimeError('GLACIER SHA256 mismatch')
    print('[h1n1-pos] ICE+GL SHA256=PASS',flush=True)
    path = WORK/'submission.csv'
    frame = pd.read_csv(path,dtype=str,keep_default_na=False)
    evidence = pd.read_parquet(WORK/'frozen_candidate_evidence.parquet',
                               columns=['molecule_id','processed','library_max'])
    eligible = evidence[evidence.processed].groupby('molecule_id').library_max.max()
    test = found('test.parquet','enveda-CASMI26-molecule-id-mass-spectra')
    all_polarity = pd.read_parquet(test,columns=['molecule_id','adduct','ionization_mode'])
    neg = set(all_polarity.loc[all_polarity.adduct.astype(str).str.endswith('-')
               | all_polarity.ionization_mode.astype(str).str.lower().isin(['negative','neg','-1','-']),
               'molecule_id'].astype(str))
    spectra = pd.read_parquet(WORK/'effective_query_spectra.parquet')
    spectra.molecule_id = spectra.molecule_id.astype(str)
    spectra = spectra[spectra.molecule_id.isin(eligible.index.astype(str)) & spectra.adduct.isin(POS)]
    q = {}
    for r in spectra.itertuples(index=False):
        if r.molecule_id in neg or not math.isfinite(r.precursor_mz):
            continue
        ce = getattr(r,'collision_energy_ev',[])
        ce = np.asarray(ce,dtype=float).reshape(-1)
        mz,it = np.asarray(r.ms2_mzs,float),np.asarray(r.ms2_normalized_intensities,float)
        keep = np.isfinite(mz)&np.isfinite(it)&(mz>0)&(it>0)
        if keep.sum() >= 3:
            spec = dict(mz=mz[keep].tolist(),it=it[keep].tolist(),prec=float(r.precursor_mz),
                        adduct=r.adduct,mode='positive',ce_ev=ce[np.isfinite(ce)].tolist(),
                        instrument='timsTOF',instrument_type='timsTOF')
            q.setdefault(r.molecule_id,[]).append(spec)

    @lru_cache(maxsize=15000)
    def formula(s):
        mol = Chem.MolFromSmiles(s)
        return rdMolDescriptors.CalcMolFormula(mol) if mol is not None else None

    requests_ice, requests_gl, rows = [], [], {}
    for r in frame.itertuples(index=False):
        mid = r.molecule_id
        if mid not in q or mid not in eligible:
            continue
        lock = float(eligible[mid]) >= .80
        smis = [s for s in r.smiles.split(';') if s][:25]
        groups = {}
        for i,s in enumerate(smis):
            form = formula(s)
            if form and (i or not lock):
                groups.setdefault(form,[]).append(i)
        groups = [g for g in groups.values() if len(g)>=2]
        ice_specs = [s for s in q[mid] if s['adduct'] in ('[M+H]+','[M+Na]+')]
        gl_specs = gl_input(q[mid])
        if not groups or not ice_specs or not gl_specs:
            continue
        decoys = [smis[i] for g in groups for i in g]
        requests_ice.append(dict(mid=mid,cands=decoys,spectra=ice_specs))
        requests_gl.append(dict(mid=mid,cands=decoys,spectra=gl_specs))
        rows[mid] = dict(smiles=smis,keys=smis,groups=groups,lock=lock)
    if not rows:
        raise RuntimeError('No positive same-formula groups with paired adduct coverage')

    site = str(WORK/'m1_ice_site')
    _claw_preseed_site(str(ice),site)
    sys.path.insert(0,str(ice))
    import fuse as ice_fuse
    ice_budget = max(1,int((DEADLINE-time.monotonic()-60)/2))
    a = ice_fuse.run_ice(str(ice),requests_ice,workdir=str(WORK/'m1_ice_work'),device='cuda',
                        budget_s=ice_budget,site=site,grace_s=20,extra_args=['--any-rdkit']) or {}
    gl_budget = int(DEADLINE-time.monotonic()-30)
    if gl_budget <= 0:
        raise TimeoutError('No GLACIER budget after ICEBERG')
    b,_ = launch_model('gl',gl,gr,requests_gl,site,ice/'wheels',gl_budget)
    changes, low, high, covered = {}, 0, 0, 0
    for mid,r in rows.items():
        scores = a.get(mid,{}), b.get(mid,{})
        if not any(sum(all(isinstance(x.get(r['smiles'][i]),(float,int)) and
                            math.isfinite(x[r['smiles'][i]]) for x in scores) for i in g)>=2
                   for g in r['groups']):
            continue
        covered += 1
        rank = same_formula_isomer_rerank(r,*scores,.20 if r['lock'] else .25,r['lock'])
        if rank[0] != 0:
            if r['lock']:
                high += 1
            else:
                low += 1
        if any(i!=j for i,j in enumerate(rank)):
            changes[mid]=';'.join(r['smiles'][j] for j in rank)
    if not covered:
        raise RuntimeError('No same-formula groups had paired finite scores')
    assert not high and not changes.keys() & neg
    del a,b
    gc.collect()
    import torch
    torch.cuda.empty_cache()
    if time.monotonic() > DEADLINE:
        raise TimeoutError('H1N1 wall guard exceeded')
    if changes:
        frame['smiles'] = [changes.get(mid,smiles) for mid,smiles in frame.itertuples(index=False,name=None)]
        temp = path.with_suffix('.h1n1.tmp')
        frame.to_csv(temp,index=False)
        os.replace(temp,path)
    print(f'[h1n1-pos] n_groups={sum(len(r["groups"]) for r in rows.values())} paired_rows={covered}'
          f' n_changed={len(changes)} rank1_changed_lt80={low} rank1_changed_ge80={high}'
          f' negative_changed=0 secs={time.monotonic()-start:.2f}',flush=True)


try:
    overlay(SESSION_START,RERUN)
except Exception as exc:
    if not RERUN:
        raise
    print(f'[h1n1-pos] fallback {type(exc).__name__}: {exc}',flush=True)
