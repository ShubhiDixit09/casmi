import contextlib
import io
import os
import traceback

LOG = __import__('sys').stdout


def emit(*fields):
    print('M09|' + '|'.join(map(str,fields)),file=LOG,flush=True)


def run():
    global bank
    torch.set_num_threads(2)
    froot=next(p.parent.parent for p in root.rglob('fiora_OS_v1.0.0_state.pt'))
    fw=[str(p) for p in (froot/'wheels').glob('*.whl') if 'none-any' in p.name]
    subprocess.run([sys.executable,'-m','pip','install','-q','--no-index','--no-deps',*fw],
                   check=True,capture_output=True)
    sys.path.insert(0,str(froot/'source'))
    from types import ModuleType
    import fiora.visualization
    # SimulationFramework uses this module only in its plotting method.
    visualizer='fiora.visualization.spectrum_visualizer'
    sys.modules[visualizer]=ModuleType(visualizer)
    import torch_geometric
    # dill is needed by the upstream legacy serializer import only. This path
    # uses the official state dict exclusively.
    import importlib.util
    if importlib.util.find_spec('dill') is None:
        import pickle
        sys.modules['dill']=pickle
    gpu=FioraSpectrumPredictor(froot/'models','cuda')
    cpu=FioraSpectrumPredictor(froot/'models','cpu')
    peaks=[[],[]]
    for a,sizes in zip(('[M+H]+','[M-H]-'),peaks):
        for smi in ('Cn1c(=O)c2c(ncn2C)n(C)c1=O','O=C(O)c1ccccc1O'):
            g=gpu.predict(smi,a,20.)
            c=cpu.predict(smi,a,20.)
            assert len(g[0]) and len(c[0])
            sizes.append(f'{len(g[0])}/{len(c[0])}')
    del cpu
    emit('FIORA_SMOKE','PASS','pos_peaks='+','.join(peaks[0]),'neg_peaks='+','.join(peaks[1]))
    pmeta=pd.read_parquet(next(p for p in root.rglob('pool_meta.parquet') if 'casmi26-v2-pool' in p.parts))
    npbank=set(pmeta.loc[pmeta.src.ge(2),'key'])
    st=pd.read_parquet(next(root.rglob('train_structs.parquet')),columns=['inchikey14','key'])
    keymap=dict(zip(st.inchikey14,st.key))
    labels=pd.read_parquet(parquet,columns=['inchikey14','ingest_lib']).drop_duplicates()
    npkeys=set(labels.loc[labels.ingest_lib.eq('enveda-np-examples'),'inchikey14'].dropna())
    other=set(labels.loc[labels.ingest_lib.ne('enveda-180'),'inchikey14'].dropna())
    keys180=set(labels.loc[labels.ingest_lib.eq('enveda-180'),'inchikey14'].dropna())-other
    unseen=[k for k in sorted(keys180) if k in keymap and keymap[k] not in npbank and k not in npbank]
    rng=np.random.default_rng(9026)
    selected=npkeys|set(rng.choice(unseen,min(1300,len(unseen)),replace=False))
    frame=pd.read_parquet(parquet,columns=cols,filters=[('inchikey14','in',sorted(selected)),
                                                       ('adduct','in',['[M+H]+','[M-H]-'])])
    groups={}
    for (k,a),g in frame.groupby(['inchikey14','adduct']):
        if k in npkeys:
            g=g[g.ingest_lib.eq('enveda-np-examples')]
        if len(g): groups[k,a]=g
    del frame,labels
    arms=[('NP','[M+H]+'),('NP','[M-H]-'),('UNSEEN_PROXY','[M+H]+'),('UNSEEN_PROXY','[M-H]-')]
    rows={x:[] for x in arms}
    def prepare(k,a,g):
        r=g.iloc[0]
        m=np.asarray(r.ms2_mzs,float); it=np.asarray(r.ms2_normalized_intensities,float)
        prec=float(r.precursor_mz)
        if len(m)<3 or not np.isfinite(prec): return
        e=np.asarray(r.collision_energy_ev if r.collision_energy_ev is not None else [],float).reshape(-1)
        e=e[np.isfinite(e)]
        ce=float(e.mean()) if len(e) else np.nan
        truth=str(r.normalized_smiles); tk=chem.score_key(truth)
        xx=chem.raw_fingerprint(truth)
        if tk is None or xx is None: return
        mass=prec-(1.007276 if a=='[M+H]+' else -1.007276)
        lo,hi=np.searchsorted(vm,[mass*(1-5e-6),mass*(1+5e-6)])
        candidates=[truth]; fs=[xx[bits]]; ps=[0.]; seen={tk}
        for j in lo+np.argsort(-prior[lo:hi],kind='stable')[:48]:
            sm=bytes(data[int(off[j]):int(off[j+1])]).decode('ascii')
            sk=chem.score_key(sm)
            if not sk or sk in seen: continue
            raw=chem.raw_fingerprint(sm)
            if raw is None: continue
            seen.add(sk); candidates.append(sm); fs.append(raw[bits]); ps.append(float(prior[j]))
        if len(candidates)<15: return
        from casmi import fpnet as _fp
        pm,pi=_fp.prep_peaks(m,it,prec)
        inp=dict(mz=pm,it=pi,prec=prec,ce=ce if np.isfinite(ce) else 0.,ce_known=float(np.isfinite(ce)),
                 adduct_ix=chem.adduct_index(a),n_merged=1,mode=1. if a.endswith('+') else -1.)
        z=1.5*bank.logits_el([inp])[0][0]
        scores=zscore(np.asarray(fs)@z)+.25*np.asarray(ps)
        take=np.r_[0,1+np.argsort(-scores[1:],kind='stable')[:14]]
        spec=dict(mz=m.tolist(),it=it.tolist(),prec=prec,adduct=a,mode='positive' if a.endswith('+') else 'negative',
                  instrument=str(r.instrument_type),ce_ev=e.tolist(),ce_orig=str(r.collision_energy_orig),
                  ce_units=str(r.collision_energy_orig_units))
        return dict(key=k,adduct=a,smiles=[candidates[j] for j in take],base=scores[take],spec=spec,ce=ce,truth=0)
    queues={arm:iter(rng.permutation(sorted(k for k,a in groups if a==arm[1] and ((k in npkeys)==(arm[0]=='NP'))))) for arm in arms}
    active=set(arms)
    while active and time.monotonic()-started<215:
        for arm in arms:
            if arm not in active: continue
            k=next(queues[arm],None)
            if k is None: active.remove(arm); continue
            row=prepare(k,arm[1],groups[k,arm[1]])
            if row: rows[arm].append(row)
            if len(rows[arm])==80: active.remove(arm)
    del bank
    torch.cuda.empty_cache()
    emit('COHORTS',*(f'{name}:{a}={len(rows[name,a])}' for name,a in arms),'external_overlap=unverified','VT=prior48_shortlist')
    panel=[]
    try:
        pc=pd.read_parquet(next(p for p in root.rglob('main_candidates.parquet') if 'panel-benchmark' in str(p)))
        for k,g in pc[(pc.scenario=='structure_in_pool_no_reference') & (pc['rank']<=15)].groupby('molecule'):
            raw=k if (k,'[M-H]-') in groups else next((r for r in npkeys if keymap.get(r)==k and (r,'[M-H]-') in groups),None)
            if raw is None: continue
            r=groups[raw,'[M-H]-'].iloc[0]
            g=g.sort_values('rank')
            ids=g.pool_row.to_numpy()
            if len(ids)!=15 or not np.all((ids>=0)&(ids<len(pmeta))): continue
            if not np.array_equal(pmeta.key.iloc[ids].to_numpy(),g.candidate_key.to_numpy()): continue
            hit=np.flatnonzero(g.candidate_key.to_numpy()==k)
            e=np.asarray(r.collision_energy_ev if r.collision_energy_ev is not None else [],float).reshape(-1)
            e=e[np.isfinite(e)]
            panel.append(dict(key=raw,adduct='[M-H]-',smiles=pmeta.smiles.iloc[ids].tolist(),
                              base=-1.5*np.log(np.arange(1,16)),spec=dict(mz=r.ms2_mzs,it=r.ms2_normalized_intensities),
                              ce=float(e.mean()) if len(e) else np.nan,truth=int(hit[0]) if len(hit) else -1))
    except Exception as exc:
        emit('PANEL_SETUP','ERROR',type(exc).__name__+':'+str(exc).replace('\n',' ')[:160])
    def observation(r):
        return r['spec']['mz'],r['spec']['it']
    def fiora(row,blind):
        vals=[]; shuffled=[]
        ce=row['ce']
        conditions=[ce] if 1<ce<=100 else [10.,20.,40.]
        for s in row['smiles']:
            pair=[gpu.predict(s,row['adduct'],e) for e in conditions]
            vals.append(np.mean([np.mean(score_pair(observation(row),p)) for p in pair]))
            shuffled.append(np.mean([np.mean(score_pair(observation(blind),p)) for p in pair]))
        row['f']=np.asarray(vals); row['fb']=np.asarray(shuffled)
    gl_items=[]
    for arm in arms:
        if arm[1]!='[M+H]+' or len(rows[arm])<2: continue
        batch=rows[arm]
        for i,r in enumerate(batch):
            rid=f'{arm[0]}_{i}'
            r['id']=rid
            gl_items.extend([dict(mid=rid,cands=r['smiles'],spectra=[r['spec']]),
                             dict(mid=rid+'_blind',cands=r['smiles'],spectra=[batch[(i+1)%len(batch)]['spec']])])
    gl_job=None; gl_started=time.monotonic()
    if gl_items and gl_started-started<420:
        inp,out=work/'m09_gl_in.json',work/'m09_gl_out.json'
        inp.write_text(json.dumps(gl_items,allow_nan=False))
        gl_job=subprocess.Popen([sys.executable,str(gl/'gl_runner.py'),str(gl),str(inp),str(out),'--device','cuda',
                                 '--budget','125','--site',str(site),'--wheels',str(ice/'wheels'),'--any-rdkit'],
                                stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    tfi=0.; nfi=0; errors=0
    by=[rows[a] for a in arms]+[panel]
    for i in range(max(map(len,by),default=0)):
        for batch in by:
            if len(batch)<2 or i>=len(batch) or time.monotonic()-started>=530: continue
            t=time.monotonic()
            try:
                fiora(batch[i],batch[(i+1)%len(batch)])
                nfi+=len(batch[i]['smiles'])
            except Exception:
                errors+=1
            tfi+=time.monotonic()-t
        if time.monotonic()-started>=530: break
    ngl=0; glms=float('nan')
    if gl_job is not None:
        try:
            gl_job.wait(timeout=max(1,540-(time.monotonic()-started)))
        except subprocess.TimeoutExpired:
            gl_job.kill(); gl_job.wait()
        if out.exists():
            scores=json.loads(out.read_text())
            meta_path=Path(str(out)+'.meta.json')
            meta=json.loads(meta_path.read_text()) if meta_path.exists() else {}
            ngl=sum(sum(isinstance(v,(int,float)) and np.isfinite(v) for v in d.values()) for d in scores.values())
            if ngl: glms=1000*float(meta.get('seconds') or (time.monotonic()-gl_started))/ngl
            for arm in arms:
                for r in rows[arm]:
                    if 'id' not in r: continue
                    vv=[[scores.get(r['id']+ext,{}).get(s) for s in r['smiles']] for ext in ('','_blind')]
                    if all(isinstance(v,(int,float)) and np.isfinite(v) for p in vv for v in p):
                        r['g'],r['gb']=map(np.asarray,vv)
    def metrics(seq, fn):
        ranks=[]
        for r in seq:
            s=fn(r); j=r['truth']
            ranks.append(100 if j<0 else 1+int(np.count_nonzero(np.delete(s,j)>=s[j])))
        return (np.mean([1/v if v<=25 else 0 for v in ranks]),np.mean(np.asarray(ranks)==1)) if ranks else (float('nan'),float('nan'))
    def report(arm,name,subset,fn,blind=None):
        m,t=metrics(subset,fn)
        bm,bt=metrics(subset,blind) if blind else (float('nan'),float('nan'))
        fields=[f'n={len(subset)}',f'mrr={m:.6f}',f'top1={t:.6f}']
        if blind: fields += [f'blind_mrr={bm:.6f}',f'blind_top1={bt:.6f}',f'delta_spec={m-bm:.6f}']
        emit(*arm,name,*fields)
    for arm in arms:
        batch=rows[arm]
        report(arm,'BASE',batch,lambda r:r['base'])
        for letter,name in [('f','FIORA'),('g','GLACIER')]:
            if letter=='g' and arm[1]!='[M+H]+': continue
            sub=[r for r in batch if letter in r]
            report(arm,name,sub,lambda r:r[letter],lambda r:r[letter+'b'])
            report(arm,name+'_BLEND',sub,lambda r:r['base']+.5*zscore(r[letter]))
        if arm[1]=='[M+H]+':
            report(arm,'DUAL',[r for r in batch if 'f' in r and 'g' in r],
                   lambda r:r['base']+.35*zscore(r['f'])+.35*zscore(r['g']))
    panel=[r for r in panel if 'f' in r]
    def locked(r):
        x=r['base']+.5*zscore(r['f']); x[0]=np.inf
        return x
    emit('PANEL_NEG',f'n={len(panel)}',*(f'{name}={metrics(panel,fn)[0]:.6f}' for name,fn in [
         ('base_mrr',lambda r:r['base']),('fiora_solo',lambda r:r['f']),('blend_r2_25',locked),
         ('blend_all',lambda r:r['base']+.5*zscore(r['f'])),('blind_mrr',lambda r:r['fb'])]))
    emit('SPEED',f'fiora_gpu_ms_per_candidate={1000*tfi/max(1,nfi):.3f}',f'fiora_candidates={nfi}',
         f'fiora_errors={errors}',f'glacier_gpu_ms_per_candidate={glms:.3f}',f'glacier_scores={ngl}')


try:
    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
        exec(HELPER,globals())
        exec(FIORA,globals())
        exec(SCORING,globals())
        run()
except Exception as exc:
    emit('ERROR',type(exc).__name__,str(exc).replace('\n',' ')[:220],traceback.extract_tb(exc.__traceback__)[-1].lineno)
    for frame in traceback.extract_tb(exc.__traceback__)[-3:]:
        emit('TB',os.path.basename(frame.filename),frame.lineno,frame.name,frame.line or '')
finally:
    emit('RUNTIME',f'{time.monotonic()-started:.2f}s' if 'started' in globals() else 'unavailable')
