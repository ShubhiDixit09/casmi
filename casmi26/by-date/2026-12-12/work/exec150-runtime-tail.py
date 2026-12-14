import ast
import threading
import math as _ig_math
import importlib.util
import signal

def budget():
    left=int(deadline-time.monotonic())
    if left<1:raise TimeoutError('Diagnostic wall guard reached')
    return left

def check_package(runner,names,pins):
    pkg=one(runner,'casmi26-attributed-v4g-reproduction-assets').parent
    manifest=json.loads((pkg/'MANIFEST.json').read_text())['files']
    for name in (runner,*names):
        record=manifest[name]
        expected=record['sha256'] if isinstance(record,dict) else record
        actual=digest(pkg/name)
        assert actual==expected and actual.startswith(pins.get(name,''))
        print(f'DIAG_PIN|file={name}|sha256={actual}',flush=True)
    return pkg

def patch_runner(original,destination,capture):
    source=_q3_sparse_runner(original)
    a='def score_molecule(plan, cands, cache):'
    b='sc = score_molecule(plans[mid], cands, pred.cache)'
    c='            s = entropy_sim(qm, qp, pm, pp, TOL, PPM)'
    assert all(source.count(x)==1 for x in (a,b,c))
    source=source.replace(a,a.replace('cache):','cache, mid):')).replace(b,b.replace('pred.cache)','pred.cache, mid)'))
    source=source.replace('ce_bucket(spectrum_ce(sp)),strong))',
        "ce_bucket(spectrum_ce(sp)),strong,float(sp['prec'])))")
    source=source.replace('for _, _, ad, ins, ceb, _ in plan:', 'for _, _, ad, ins, ceb, _, _ in plan:')
    source=source.replace('        for qm, qp, ad, ins, ceb, strong in plan:',
        '        for scan, (qm, qp, ad, ins, ceb, strong, precursor) in enumerate(plan):')
    hook="""            if np.isfinite(s):
                with open(_diag_path,'a') as _cap:
                    _cap.write(_diag_json.dumps([str(mid),c,scan,str(ad),str(ceb),precursor,qm.tolist(),qp.tolist(),pm.tolist(),pp.tolist(),float(s)])+'\\n')
"""
    source=source.replace(c,c+'\n'+hook)
    doc=ast.parse(source).body[0]
    assert isinstance(doc,ast.Expr) and isinstance(doc.value,ast.Constant) and isinstance(doc.value.value,str)
    lines=source.splitlines(keepends=True)
    lines.insert(doc.end_lineno,'import json as _diag_json\n_diag_path='+repr(str(capture))+'\n')
    source=''.join(lines)
    assert ast.get_docstring(ast.parse(source))
    compile(source,str(original),'exec')
    if destination.is_symlink():destination.unlink()
    destination.write_text(source)

def read_capture(path,precursors,request_meta):
    peaks={}
    if not path.exists():return peaks
    for line in path.read_text().splitlines():
        try:mid,sm,scan,ad,ce,prec,om,op,pm,pp,score=json.loads(line)
        except json.JSONDecodeError:continue
        mid,sid=request_meta[mid]
        scan=sid
        precursors[mid,scan]=prec
        peaks.setdefault((mid,scan),{})[sm]=(ad,ce,om,op,pm,pp,score)
    return peaks

def contrast_table(peaks,precursors,requests):
    cond=defaultdict(list)
    donors=defaultdict(dict)
    for (mid,scan),scores in peaks.items():
        a,b=requests[mid]
        if a in scores and b in scores:
            ad,ce,om,op,*_=scores[a]
            donors[ad].setdefault(mid,(precursors[mid,scan],om,op))
    for (mid,scan),scores in peaks.items():
        a,b=requests[mid]
        if a not in scores or b not in scores:continue
        ad,ce,om,op,am,ap,_=scores[a]
        _,_,_,_,bm,bp,_=scores[b]
        pc=precursors[mid,scan]
        pa,pb=(am,ap),(bm,bp)
        v,n=contrast(om,op,pa,pb,pc)
        assert abs(v+contrast(om,op,pb,pa,pc)[0])<1e-9
        binary=contrast(om,op,pa,pb,pc,binary=True)[0]
        shift=contrast(om,op,pa,pb,pc,shift=3.14159)[0]
        other=min(((abs(x[0]-pc),key,x) for key,x in donors[ad].items() if key!=mid),default=None)
        donor=contrast(other[2][1],other[2][2],pa,pb,pc)[0] if other else None
        cond[mid,ad,ce].append((v,n,binary,shift,donor))
    grouped=defaultdict(list)
    for (mid,_,_),values in cond.items():
        grouped[mid].append([fmean(a) if (a:=[v[i] for v in values if v[i] is not None]) else np.nan for i in range(5)])
    return {mid:dict(zip(('contrast','n_diag','binary','shift','donor','n_cond'),
                         (*[fmean(a) if (a:=[x for x in column if isfinite(x)]) else np.nan for column in zip(*values)],len(values))))
            for mid,values in grouped.items()}

def save_cache(records):
    p=WORK/'diag_ion_top2_cache.parquet'
    temp=p.with_suffix('.tmp')
    table=pd.DataFrame(records)
    table.to_parquet(temp,index=False)
    temp.replace(p)
    csv=p.with_suffix('.csv')
    tmp_csv=csv.with_suffix('.csv.tmp')
    table.to_csv(tmp_csv,index=False)
    tmp_csv.replace(csv)

def evaluate(records):
    dat=pd.DataFrame(records)
    r=df[~df.blind].copy()
    lookup={(x.panel,x.q):(x.swap_rr,x.margin) for x in dat.itertuples(index=False)}
    weights=dat.pivot(index=['panel','q'],columns='model',values='contrast')
    stats=dat.groupby(['panel','q'])[['n_diag','shift','binary','donor']].mean()
    mean=weights.mean(axis=1)
    arms={}
    for t in (.10,.15,.20,.25):arms[f'DIAG_MEAN_T{round(100*t):02}']=(mean>=t)&stats.n_diag.ge(2)
    for t in (.10,.15):arms[f'DIAG_BOTH_T{round(100*t):02}']=(mean>=t)&weights.reindex(columns=['ICEBERG','GLACIER']).gt(0).all(axis=1)&stats.n_diag.ge(2)
    margin=pd.Series({k:v[1] for k,v in lookup.items()})
    for t in (.05,.10,.15):arms[f'DIAG_MSAGG_CONFIRM_T{round(100*t):02}']=(mean>=t)&stats.n_diag.ge(2)&margin.gt(0)
    for model,short in [('ICEBERG','ICE'),('GLACIER','GL')]:
        single=dat[dat.model.eq(model)].set_index(['panel','q'])
        arms[f'DIAG_{short}_ONLY_T15']=(single.contrast.ge(.15)&single.n_diag.ge(2)).reindex(mean.index,fill_value=False)
    # Veto orientation is pre-swap incumbent A to challenger B. Capture order is the reverse.
    veto_contrast=-mean
    swapped=dat.groupby(['panel','q']).proxy_swapped.first()
    arms['DIAG_SWAP_VETO']=swapped & veto_contrast.le(-.15) & stats.n_diag.ge(2)
    arms['DIAG_BINARY_T15']=stats.binary.ge(.15)&stats.n_diag.ge(2)
    arms['DIAG_BLIND_T15']=stats['shift'].ge(.15)&stats.n_diag.ge(2)
    cohorts={'NP234':r.panel.eq('NP234'),'M76_disjoint':r.cohort.eq('M76_disjoint'),
             'NP123_disjoint':r.cohort.eq('M76_disjoint')&r.natural_slice}
    receipt=[];changed=[]
    for name,mask in cohorts.items():
        part=r[mask]
        index=pd.MultiIndex.from_frame(part[['panel','q']])
        old=part.proxy.to_numpy()
        alternative=np.array([lookup.get(k,(v,0))[0] for k,v in zip(index,old)])
        draws=np.random.default_rng(12012).integers(len(old),size=(5000,len(old)))
        for arm,flips in arms.items():
            selected=flips.reindex(index,fill_value=False).to_numpy()
            assert not (selected & part.sim.ge(.80).to_numpy()).any()
            new=np.where(selected,alternative,old)
            d=new-old
            control=np.where(arms['DIAG_BLIND_T15'].reindex(index,fill_value=False).to_numpy(),alternative-old,0.)
            lo,hi=np.quantile(d[draws].mean(axis=1),[.025,.975])
            receipt.append(dict(cohort=name,arm=arm,mrr=new.mean(),delta=d.mean(),lo=lo,hi=hi,
                wins=sum(d>0),losses=sum(d<0),lost_first=sum((old==1)&(new<1)),new_first=sum((old<1)&(new==1)),
                drop_best=(d.sum()-max(0,d.max()))/max(1,len(d)-1),real_minus_blind=(d-control).mean(),changed=sum(selected)))
            changed.extend((name,arm,*k,a,b) for k,a,b in zip(index[selected],old[selected],new[selected]))
    out=pd.DataFrame(receipt)
    out.to_csv(WORK/'diag_ion_scorecard.csv',index=False)
    pd.DataFrame(changed,columns=['cohort','arm','panel','q','old_rr','new_rr']).to_csv(WORK/'diag_ion_changed.csv',index=False)
    print(out.to_string(index=False),flush=True)
    winners=[arm for arm,g in out.groupby('arm') if 'CTRL' not in arm and arm not in ('DIAG_BINARY_T15','DIAG_BLIND_T15')
             and (g[['delta','drop_best','real_minus_blind']]>0).all().all()]
    print('PROMOTE_DIAG_ION_SUB_Q8='+','.join(winners) if winners else 'DIAG_ION_HOLD_OR_DROP',flush=True)

def finite_list(values):
    if values is None:return []
    return [float(v) for v in np.atleast_1d(values) if np.isfinite(v)]

def physics_spectrum(row):
    mz=np.asarray(row.ms2_mzs,dtype=float);it=np.asarray(row.ms2_normalized_intensities,dtype=float)
    keep=np.isfinite(mz)&np.isfinite(it)&(mz>0)&(it>0)
    ces=finite_list(row.collision_energy_ev)
    return dict(mz=mz[keep].tolist(),it=it[keep].tolist(),prec=float(row.precursor_mz),
                ce=float(np.mean(ces)) if ces else None,adduct=str(row.adduct),
                mode=str(row.ionization_mode).lower(),instrument=str(row.instrument_type))

def run_child(args,gpu,timeout):
    peak=[]
    stop=threading.Event()
    def sample():
        while not stop.is_set():
            try:
                values=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used',
                    '--format=csv,noheader,nounits'],text=True,timeout=3)
                peak.append(int(values.strip()))
            except (OSError,ValueError,subprocess.SubprocessError):
                pass
            stop.wait(.25)
    sampler=threading.Thread(target=sample,daemon=True)
    sampler.start()
    try:
        receipt=subprocess.run(args,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu)},
                               capture_output=True,text=True,timeout=timeout)
    finally:
        stop.set()
        sampler.join()
    if receipt.returncode:
        for stream in (receipt.stdout,receipt.stderr):
            print('\n'.join(stream.splitlines()[-30:]),flush=True)
        receipt.check_returncode()
    assert peak,'GPU telemetry unavailable'
    return max(peak)

def run_diagnostics():
    clock=time.monotonic()
    parity=df[~df.blind]
    for expected,subset in ((.925142,parity[parity.panel=='NP234']),
                            (.664177,parity[parity.cohort=='M76_disjoint']),
                            (.808246,parity[parity.natural_slice & parity.cohort.eq('M76_disjoint')])):
        assert abs(subset.proxy.mean()-expected)<1e-6
    items={k:v for k,v in DIAG_ITEMS.items() if k[0]=='NP234' or
           not parity.loc[parity.panel.eq(k[0])&parity.q.eq(k[1]),'key'].isin(npkeys).any()}
    np_count=sum(k[0]=='NP234' for k in items)
    print(f'DIAG_ELIGIBLE|np234={np_count}|m76_disjoint={len(items)-np_count}|total_pairs={len(items)}',flush=True)
    ice=check_package('ice_runner.py',('ckpt/gen.pt','ckpt/inten.pt','fuse.py'),{'ckpt/gen.pt':'deef0451','ckpt/inten.pt':'c49e330e'})
    gl=check_package('gl_runner.py',('ckpt/glacier.pt','gl_fuse.py'),{'ckpt/glacier.pt':'9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12'})
    req={f'{panel}:{q}':value[0] for (panel,q),value in items.items()}
    id_map={f'{panel}:{q}':(panel,q) for panel,q in items}
    plans={'iceberg':[],'glacier':[]}
    request_meta={}
    cached={}
    for tag,slug,rslug,filename,*_ in specs:
        t=pd.read_parquet(one('ground_truth.parquet',slug).parent/'test.parquet')
        t=t.assign(molecule_id=t.molecule_id.astype(str),q2_sid=np.arange(len(t)))
        raw=pd.read_parquet(one(filename,rslug))
        for row in raw[(~raw.blind)&raw.view.eq('spectrum')&raw.channel.isin(plans)&raw.native.notna()].itertuples(index=False):
            cached[tag,str(row.query_id),int(row.spectrum_id),row.smiles,row.channel]=float(row.native)
        for q,g in t.groupby('molecule_id',sort=True):
            mid=f'{tag}:{q}'
            if mid not in req:continue
            rows=list(g.itertuples(index=False))
            specs_in=[physics_spectrum(row) for row in rows]
            real_h=any(x['mode']=='positive' and x['adduct']=='[M+H]+' for x in specs_in)
            for row,x in zip(rows,specs_in):
                if x['mode']!='positive':continue
                rid=f'{mid}/0/{row.q2_sid}'
                request_meta[rid]=(mid,int(row.q2_sid))
                plans['iceberg'].append(dict(mid=rid,cands=req[mid],spectra=[x]))
                gs=(x if x['adduct']=='[M+H]+' else None) if real_h else _fw_proxy(x)
                if gs is not None:plans['glacier'].append(dict(mid=rid,cands=req[mid],spectra=[gs]))
    records=[]
    with tempfile.TemporaryDirectory(dir=WORK) as istage:
        istage=Path(istage)
        _v9_stage_ice_pkg(ice,istage,root)
        for model,short,pkg,source,gpu in (('ICEBERG','ice',istage,ice,0),('GLACIER','gl',gl,gl,1)):
            channel=model.lower()
            inp=plans[channel]
            ordered=list(dict.fromkeys(request_meta[x['mid']][0] for x in inp))
            warm=set(ordered[:10])
            assert len(warm)==10
            runner=WORK/f'diag_{short}_runner.py'
            cap=WORK/(model+'.jsonl')
            patch_runner(source/(short+'_runner.py'),runner,cap)
            for label,batch in [('warmup',[x for x in inp if request_meta[x['mid']][0] in warm]),
                                ('main',[x for x in inp if request_meta[x['mid']][0] not in warm])]:
                if not batch:continue
                model_start=time.monotonic()
                input_path=WORK/f'{short}_{label}_requests.json'
                output_path=WORK/f'{short}_{label}_out.json'
                input_path.write_text(json.dumps(batch,allow_nan=False))
                remaining=budget()
                args=[sys.executable,str(runner),str(pkg),str(input_path),str(output_path),
                      '--device','cuda','--site',str(WORK/'q2_ice_site'),'--any-rdkit',
                      '--threads','4','--budget',str(remaining-10),'--chunk-jobs','700']
                if short=='gl':args+=['--wheels',str(istage/'wheels')]
                peak=run_child(args,gpu,remaining)
                receipt=json.loads(Path(str(output_path)+'.meta.json').read_text())
                assert receipt['status']=='ok' and not receipt.get('errors'),receipt
                native=json.loads(output_path.read_text())
                errors=[];sample=[]
                for rid,values in native.items():
                    mid,sid=request_meta[rid]
                    tag,q=id_map[mid]
                    for sm,value in values.items():
                        key=(tag,q,sid,sm,channel)
                        if len(sample)<5:sample.append(key)
                        if key in cached and value is not None:errors.append((q,sid,abs(value-cached[key])))
                if label=='warmup':
                    elapsed=time.monotonic()-model_start
                    print(f'DIAG_WARMUP|model={model}|mols=10|elapsed_s={elapsed:.2f}|est_total_min={elapsed*len(ordered)/600:.2f}|peak_vram_mib={peak}',flush=True)
                diffs=[v for _,_,v in errors]
                median,p95=(np.quantile(diffs,[.5,.95]) if diffs else (np.nan,np.nan))
                max_diff=max(diffs,default=float('nan'))
                worst=sorted(errors,key=lambda row:row[2],reverse=True)[:3]
                print(f'DIAG_NATIVE_PARITY|model={model}|batch={label}|n={len(errors)}|median_abs_diff={median}|p95_abs_diff={p95}|max_abs_diff={max_diff}|worst3={worst}|peak_vram_mib={peak}',flush=True)
                if label=='warmup':
                    if not errors:print('DIAG_PARITY_KEYS',sample,list(k for k in cached if k[-1]==channel)[:5],flush=True)
                    limit=1e-4 if model=='ICEBERG' else 1e-2
                    assert len(errors)>=10 and max_diff<=limit and (model=='ICEBERG' or median<=1e-3),(model,len(errors),median,max_diff)
                    if model=='GLACIER' and max_diff>1e-3:print('GLACIER_WITHIN_BATCH_DRIFT',flush=True)
                prec={}
                records=[row for row in records if row['model']!=model]
                for mid,metrics in contrast_table(read_capture(cap,prec,request_meta),prec,req).items():
                    tag,q=id_map[mid]
                    _,margin,swap_rr,proxy_swapped=items[tag,q]
                    records.append(dict(panel=tag,q=q,model=model,smiles_a=req[mid][0],smiles_b=req[mid][1],
                                        margin=margin,swap_rr=swap_rr,proxy_swapped=proxy_swapped,**metrics))
                if records:save_cache(records)
    assert records,'No complete predicted peak pairs'
    print("DIAG_SYMMETRY_PASS",flush=True)
    evaluate(records)
    print(f'DIAG_CACHE_DONE|rows={len(records)}|wall_s={time.monotonic()-clock:.3f}',flush=True)

def _diag_alarm(*_):
    raise TimeoutError('Diagnostic wall guard reached')

signal.signal(signal.SIGALRM,_diag_alarm)
run_diagnostics()
