def producer():
    import importlib.util
    import pandas as pd
    import torch
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from casmi import chem, fpnet

    if rdBase.rdkitVersion!='2026.03.3':
        raise RuntimeError(f'path=RDKit got={rdBase.rdkitVersion} expected=2026.03.3')
    deadline = time.monotonic()+4.2*3600
    device='cpu' if MAX_QUERIES else 'cuda'
    torch.set_num_threads(4)
    checkpoint=FOLD0
    net=fpnet.ModelBank([str(checkpoint)],device=device)
    bits=np.load(POOL.with_name('fp_bits.npy'))
    columns=['inchikey14','ingest_lib','normalized_smiles','precursor_mz','adduct','ionization_mode',
             'collision_energy_ev','ms2_mzs','ms2_normalized_intensities']
    keys=set(COHORT_KEYS)
    hold=set(HOLDOUT)
    q=pd.read_parquet(TRAIN,columns=columns,filters=[('inchikey14','in',sorted(keys))])
    q=q[q.adduct.isin(('[M+H]+','[M-H]-'))].dropna(subset=columns[:6]+columns[7:])
    groups={k:g for k,g in q.groupby('inchikey14')}
    meta=pd.read_parquet(TRAIN,columns=['inchikey14','adduct','precursor_mz'])
    meta=meta[~meta.inchikey14.isin(hold)].dropna()
    axes={}
    for ad,g in meta.groupby('adduct'):
        if ad in ('[M+H]+','[M-H]-'):
            g=g.sort_values('precursor_mz')
            axes[ad]=(g.precursor_mz.to_numpy(),g.inchikey14.to_numpy())
    lookup={}
    for k,g in groups.items():
        for ad,gg in g.groupby('adduct'):
            p=float(gg.precursor_mz.median())
            axis,ids=axes[ad]
            lo,hi=np.searchsorted(axis,[p*(1-1e-5),p*(1+1e-5)])
            near=np.argsort(abs(axis[lo:hi]-p),kind='stable')[:8]+lo
            lookup[k,ad]=(p,list(dict.fromkeys(ids[near])))
    donor_ids=sorted({v for _,lst in lookup.values() for v in lst})
    donors=pd.read_parquet(TRAIN,columns=columns,filters=[('inchikey14','in',donor_ids)])
    donor_groups={(k,a):g.dropna(subset=columns[:6]+columns[7:]) for (k,a),g in donors.groupby(['inchikey14','adduct'])}
    pool=pd.read_parquet(POOL,columns=['mass','smiles']).sort_values('mass')
    masses=pool.mass.to_numpy()
    vm,off,buf=[np.load(VT_DIR/f'vt_{k}.npy',mmap_mode='r') for k in ('mass','off','smiles')]
    prior=np.load(VTLP,mmap_mode='r')
    vt_parent,mapping,parent_library=build_parent_lookup(lookup,vm,hold)
    from rdkit import RDConfig
    np_dir=Path(RDConfig.RDContribDir)/'NP_Score'
    taut=rdMolStandardize.TautomerEnumerator()

    def module(path,name):
        spec=importlib.util.spec_from_file_location(name,path)
        obj=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(obj)
        return obj

    np_score=module(np_dir/'npscorer.py','m51_np_score')
    np_model=np_score.readNPModel(str(np_dir/'publicnp.model.gz'))
    features=module(V3/'features.py','m50_features')
    cfg=json.loads((V3/'config_used.json').read_text())
    v3=module(V3/'model.py','m50_model').SpectrumCandidateModel(cfg)
    state=torch.load(V3/'final_model.pt',weights_only=True,map_location='cpu')
    v3.load_state_dict(state['state_dict'],strict=True)
    del state
    v3.to(device).eval()

    @lru_cache(maxsize=12000)
    def identity(s):
        from collections import Counter
        m=Chem.MolFromSmiles(s)
        if m is None:
            return None,None,np.nan
        atoms=Counter(a.GetSymbol() for a in Chem.AddHs(m).GetAtoms())
        f=tuple(atoms[e] for e in ELEMENTS) if not atoms.keys()-set(ELEMENTS) else None
        return Chem.MolToInchiKey(taut.Canonicalize(m))[:14] or None,f,rdMolDescriptors.CalcExactMolWt(m)

    def spectra(g):
        fp,neural,raw=[],[],[]
        for r in g.head(16).itertuples(index=False):
            sp=as_spec(r)
            mz,it=fpnet.prep_peaks(r.ms2_mzs,r.ms2_normalized_intensities,r.precursor_mz)
            if len(mz)<3 or len(sp['mz'])<3:
                continue
            x,n=features.peaks(r.ms2_mzs,r.ms2_normalized_intensities,r.precursor_mz,96)
            ce=np.asarray(sp['ce_ev'])
            info,ad=features.metadata(r.precursor_mz,r.adduct,r.ionization_mode,r.collision_energy_ev)
            if n<3:
                continue
            fp.append(dict(mz=mz,it=it,prec=r.precursor_mz,adduct_ix=chem.adduct_index(r.adduct),
                           ce=float(ce.mean()) if len(ce) else 0.,ce_known=float(bool(len(ce))),
                           n_merged=1,mode=1. if r.adduct.endswith('+') else -1.))
            neural.append((x,n,info,ad))
            raw.append(sp)
        return fp,neural,raw

    def vector(recs):
        z,_=net.logits_el(recs)
        return z.mean(axis=0)

    def nn_scores(recs, fps):
        with torch.inference_mode():
            tensor=lambda a,dt:torch.as_tensor(np.asarray(a),dtype=dt,device=device)
            x,n,info,ad=zip(*recs)
            z,h=v3.encode_spectra(tensor(x,torch.float32),tensor(n,torch.long),
                                  tensor(info,torch.float32),tensor(ad,torch.long))
            f=tensor(fps,torch.float32)
            return (z@v3.encode_molecules(f).T/cfg['temperature']+
                    cfg['fp_score_weight']*(h@f.T)/cfg['fp_bits']).mean(0).cpu().numpy()

    records, req_ice, req_gl, req_fiora = [],[],[],{}
    from collections import defaultdict
    rejected=defaultdict(set)
    uncovered_blind=set()
    covered_signs=set()
    selected=0
    for (k,ad),(prec,alternates) in sorted(lookup.items(),key=lambda v:(v[0][1]!='[M+H]+',v[0][0])):
        if time.monotonic()>deadline-180:
            raise TimeoutError(f'path={TRAIN} got=deadline exceeded expected=all {len(keys)} queries')
        if k in covered_ids or (MAX_QUERIES and ad=='[M+H]+' and '+' in covered_signs):
            continue
        g=groups[k][groups[k].adduct.eq(ad)]
        item,nn,obs=spectra(g)
        if not obs:
            rejected[k].add('unusable_spectra')
            continue
        prec=obs[0]['prec']
        center=prec-(1.007276 if ad=='[M+H]+' else -1.007276)
        candidates=[]
        for d in alternates:
            dg=donor_groups.get((d,ad))
            if dg is None or dg.empty:
                continue
            dx=dg[(dg.precursor_mz-prec).abs()<=prec*1e-5]
            if dx.empty:
                continue
            cand=spectra(dx)
            if cand[2]:
                dd=cand[2][0]['prec']-(1.007276 if ad=='[M+H]+' else -1.007276)
                if abs(dd-center)<=center*1e-5:
                    candidates.append((dx.normalized_smiles.iloc[0],dd,cand))
        blind_available=bool(candidates)
        if MAX_QUERIES and ad[-1] not in covered_signs and not blind_available:
            continue
        if blind_available:
            ds,dm,(b_item,b_nn,blind)=candidates[-1]
        else:
            uncovered_blind.add(k)
            ds,dm,b_item,b_nn,blind=None,np.nan,[],[],[]
        scorelib=lambda a,b:max(pair_score(s['mz'],s['it'],t['mz'],t['it'])[0]
                               for s in a for t in b)
        direct=max((scorelib(obs,rec[2]) for _,_,rec in candidates),default=0.)
        bdirect=max((scorelib(blind,rec[2]) for sm,_,rec in candidates if sm!=ds),default=0.)
        lo,hi=np.searchsorted(masses,[center*(1-1e-5),center*(1+1e-5)])
        base = pool.iloc[lo:hi]
        truth_s=g.normalized_smiles.iloc[0]
        truth_key,truth_formula,_=identity(truth_s)
        if MAX_QUERIES and ad=='[M+H]+':
            base=base.loc[base.smiles.map(lambda s:identity(s)[1]==truth_formula).astype(bool)]
            if base.smiles.map(lambda s:identity(s)[0]).nunique()<2:
                continue
        v_lo,v_hi=np.searchsorted(vm,[center*(1-5e-6),center*(1+5e-6)])
        p=np.nan_to_num(np.asarray(prior[v_lo:v_hi],dtype=float))
        vt_ids=np.argsort(-p,kind='stable')[:128]+v_lo if k in NP_KEYS and (not MAX_QUERIES or ad=='[M-H]-') else []
        vt=[(bytes(buf[off[i]:off[i+1]]).decode('ascii'),float(prior[i])) for i in vt_ids]
        parent_ids={}
        for (sm,_),vi in zip(vt,vt_ids):
            parent_ids.setdefault(identity(sm)[0],[]).append(int(vt_parent[vi]))

        a=vector(item)
        b=vector(b_item) if blind_available else np.full_like(a,np.nan)
        union={}
        for is_vt,entries in [(False,[(s,0.) for s in base.smiles]),(True,vt)]:
            for sm,lp in entries:
                ik,formula,_=identity(sm)
                if not ik or (is_vt and ik==truth_key):
                    continue
                if ik in union:
                    union[ik][4 if is_vt else 3]=True
                    continue
                fp=chem.raw_fingerprint(sm)
                if fp is not None:
                    union[ik]=[sm,fp[bits],lp,not is_vt,is_vt,formula]
        if not union:
            rejected[k].add('no_candidates_after_dedup')
            continue
        if len(union)==1:
            rejected[k].add('one_candidate_retained')
        values=list(union.values())
        x=np.asarray([r[1] for r in values],np.float32)
        z,zb=x@a,x@b
        vt_rows=[i for i,r in enumerate(values) if r[4]]
        vt_keep=sorted(vt_rows,key=lambda i:-(z[i]+.25*values[i][2]))[:14]
        main=sorted((i for i,r in enumerate(values) if r[3]),key=lambda i:-z[i])
        limit = min(MAX_CANDS_SMOKE, 5) if MAX_QUERIES and ad=='[M+H]+' else (MAX_CANDS_SMOKE or 60)
        order=list(dict.fromkeys(vt_keep+main))[:limit]
        if not order:
            rejected[k].add('no_rankable_candidates')
            continue
        if MAX_QUERIES and ad=='[M-H]-' and '-' not in covered_signs:
            vt_evidence=[parent_features(obs,parent_ids.get(identity(values[i][0])[0],[]),ad,mapping,parent_library)[0]
                         for i in order]
            if not any(np.isfinite(v) and v>0 for v in vt_evidence):
                continue
        order=sorted(order,key=lambda i:-z[i])
        ss=[values[i][0] for i in order]
        fps=[features.structure(s)[-1] for s in ss]
        real=nn_scores(nn,fps)
        control=nn_scores(b_nn,fps) if blind_available else np.full(len(ss),np.nan)
        if ad=='[M+H]+':
            for suffix,sp in (('',obs),('_blind',blind)):
                if not sp:
                    continue
                job=dict(mid=k+suffix,cands=ss,spectra=sp)
                req_ice.append(job)
                req_gl.append(job)
        else:
            for suffix,sp in (('',obs),('_blind',blind)):
                if not sp:
                    continue
                first=sp[0]
                req_fiora[k+suffix]=dict(smiles=ss,spec=dict(mz=first['mz'],it=first['it'],
                                                            ce=first['ce_ev'][:1] or [20.]))
        for rank,(i,sm) in enumerate(zip(order,ss),1):
            parents_for_sm=parent_ids.get(identity(sm)[0],[])
            pc,pm=parent_features(obs,parents_for_sm,ad,mapping,parent_library)
            bc,bm=parent_features(blind,parents_for_sm,ad,mapping,parent_library)
            natural=float(np_score.scoreMol(Chem.MolFromSmiles(sm),np_model))
            records.append(dict(query_id=k,true_smiles=truth_s,smiles=sm,cohort='ALL_UNSEEN',
                is_np_vt15=k in NP_KEYS,upstream_oof=True,neutral_mass=center,precursor_mz=prec,
                fragment_sign=1 if ad=='[M+H]+' else -1,mz=obs[0]['mz'],intensity=obs[0]['it'],
                blind_mz=blind[0]['mz'] if blind else [],blind_intensity=blind[0]['it'] if blind else [],blind_donor_smiles=ds,blind_available=blind_available,
                blind_donor_mass=dm,direct_lib_sim=direct,blind_direct_lib_sim=bdirect,
                in_main=values[i][3],in_vt=i in vt_keep,in_analog=False,base_rank=rank,
                vt_pid_cos=pc,vt_pid_matches=pm,blind_vt_pid_cos=bc,
                blind_vt_pid_matches=bm,np_likeness=natural,base_neural=z[i],
                blind_base_neural=zb[i],v3=real[rank-1],blind_v3=control[rank-1],
                has_negative_spectrum=bool(groups[k].adduct.eq('[M-H]-').any())))
        covered_ids.add(k)
        covered_signs.add(ad[-1])
        selected+=1
        if MAX_QUERIES and selected==MAX_QUERIES:
            break
    expected=MAX_QUERIES or len(keys)
    if MAX_QUERIES and (selected!=expected or covered_signs!={'+','-'}):
        raise RuntimeError(f'path=query_selection got={(selected,covered_signs)} expected={(expected,{"+","-"})}')
    dropped=sorted(set(keys)-covered_ids) if not MAX_QUERIES else []
    skipped={k:sorted(rejected.get(k,{'no_usable_adduct_rows'})) for k in dropped}
    receipt={'expected_query_ids':sorted(keys) if not MAX_QUERIES else sorted(covered_ids),
             'real_query_ids':sorted(covered_ids),'np_query_ids':sorted(set(NP_KEYS)&(set(keys) if not MAX_QUERIES else covered_ids)),'no_blind_query_ids':sorted(uncovered_blind&covered_ids),
             'skipped':skipped}
    (WORK/'m53_query_coverage.json').write_text(json.dumps(receipt,indent=2))
    from collections import Counter
    reasons=dict(Counter(reason for rr in skipped.values() for reason in rr))
    print(f'M53_JOB3A|query_coverage|denominator={expected}|real={selected}|blind_missing={len(uncovered_blind&covered_ids)}|skipped={reasons}',flush=True)
    del net,v3
    torch.cuda.empty_cache()
    attach_physics(records,req_ice,req_gl,req_fiora,device,deadline)
    data=prepare(pd.DataFrame(records),identity)
    x,xb=transform(data),transform(data,blind=True)
    for panel,part in [('ALL_UNSEEN',data),('NP_VT15',data[data.is_np_vt15])]:
        if not part.empty and part['ice_cos'].notna().any():
            h1n1_sweep(part.assign(cohort='unseen_val_split_v2'),panel=panel)
    expected_cols=[k.replace('v80','base_neural') for k in CONTRACT['features']]
    if list(x)!=expected_cols or list(xb)!=expected_cols:
        raise ValueError(f'path=feature_contract got={list(x)} expected={expected_cols}')
    for family in ('base_neural_raw','v3_raw','ice_cos','glacier_cos','fiora_cos','abs_ppm','fragment_explained'):
        if not np.isfinite(x[family]).any() or not np.isfinite(xb[family]).any():
            raise ValueError(f'path=features/{family} got=no finite paired coverage expected=nonzero')
    vt_pos=int((x.vt_pid_cos>0).sum())
    np_count=int(np.isfinite(x.np_likeness).sum())
    if not vt_pos or np_count!=len(data):
        raise ValueError(f'path=VT/NP features got={(vt_pos,np_count)} expected=positive VT coverage and all NP scores')
    print(f'M51_FEATURES|vt_pid_nonzero={vt_pos}|np_likeness_finite={np_count}|rows={len(data)}',flush=True)
    out=data.drop(columns=['formula']).join(x.add_prefix('feature_')).join(xb.add_prefix('blind_feature_'))
    for name in ('m47_oof_candidate_features.parquet','m47_candidates.parquet'):
        out.to_parquet(WORK/name,index=False)
    receipt=dict(rdkit='2026.03.3',baseline='fold0 candidate-order proxy',blind='matched-mass spectrum replacement',
                 grouping='tautomer-canonical InChIKey14',features=list(x),rows=len(out),query_denominator=expected,query_coverage_file='m53_query_coverage.json')
    for name in ('manifest.json','m47_manifest.json'):
        (WORK/name).write_text(json.dumps(receipt,indent=2))
    print(f'JOB3A_E2E_PASS queries={selected} rows={len(out)} columns={len(out.columns)} features=36/36',flush=True)