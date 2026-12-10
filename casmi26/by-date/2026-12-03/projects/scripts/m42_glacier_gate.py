def evaluate_cf(physics, train, pool, held):
    assert len(physics)==174, ('M41 cohort drift',len(physics))
    ice = found('ice_runner.py',ASSETS,'casmi26-iceberg').parent
    gr = found('gl_runner.py',ASSETS,'casmi26-glacier')
    gl = gr.parent
    assert sha(gl/'ckpt/glacier.pt')==GL_SHA
    check_checkpoints(ice,['ckpt/gen.pt','ckpt/inten.pt'])
    site = str(WORK/'ice_site')
    _claw_preseed_site(str(ice),site)
    deadline = START+4.8*3600
    train_deadline = min(time.monotonic()+4.2*3600,deadline-32*60)
    worker = WORK/'m42_glacier_train.py'
    worker.write_text(TRAIN_WORKER)
    cfg = WORK/'m42_glacier_train.json'
    cfg.write_text(json.dumps(dict(pkg=str(gl),site=site,wheels=str(ice/'wheels'),
                                   train=str(train),pool=str(pool),held=sorted(held),out=str(WORK),
                                   train_deadline=train_deadline)))
    subprocess.run([sys.executable,str(worker),str(cfg)],check=True,
                   timeout=max(1,train_deadline-time.monotonic()+30))
    best = WORK/'glacier_cf_best.pt'
    assert best.is_file() and (WORK/'glacier_cf_final.pt').is_file()
    sys.path.insert(0,str(ice))
    import fuse as ice_fuse
    req = {'ice':[],'gl':[]}
    for i,row in enumerate(physics):
        donor = physics[(i+1)%len(physics)]['spectra']
        for suffix,ss in [('',row['spectra']),('_blind',donor)]:
            for kind,spec in [('ice',[s for s in ss if s['adduct']=='[M+H]+'] or gl_input(ss)),
                              ('gl',gl_input(ss))]:
                if spec:
                    req[kind].append(dict(mid=row['id']+suffix,cands=row['smiles'],spectra=spec))
    budget = min(480,int((deadline-time.monotonic()-180)/3))
    if budget < 60:
        raise TimeoutError('Insufficient time for three matched physics runs')
    ice_scores = ice_fuse.run_ice(str(ice),req['ice'],workdir=str(WORK/'m42_ice'),
                                  device='cuda',budget_s=budget,site=site,grace_s=20,
                                  extra_args=['--any-rdkit']) or {}
    gl_in = WORK/'m42_gl_in.json'
    gl_in.write_text(json.dumps(req['gl'],allow_nan=False))
    maps = []
    for label,ckpt in [('stock',gl/'ckpt/glacier.pt'),('cf',best)]:
        out = WORK/f'm42_{label}.json'
        subprocess.run([sys.executable,str(gr),str(gl),str(gl_in),str(out),'--device','cuda',
                        '--site',site,'--wheels',str(ice/'wheels'),'--any-rdkit',
                        '--budget',str(budget),'--ckpt',str(ckpt),'--chunk-jobs','192','--threads','2'],
                       check=True,timeout=budget+60)
        maps.append(json.loads(out.read_text()))

    values = {k:[] for k in ('solo','ice50')}
    stock_blinds = {k:[] for k in values}
    for row in physics:
        mid = row['id']
        smi = row['smiles']
        scores = {suffix:[a.get(mid+suffix,{}) for a in (*maps,ice_scores)] for suffix in ('','_blind')}
        if any(sum(all(isinstance(a.get(s),(int,float)) and math.isfinite(a[s]) for a in arms)
                   for s in smi)<2 for arms in scores.values()):
            continue
        for label,results in values.items():
            rr_pairs = []
            for suffix in ('','_blind'):
                stock, cf, ice_arm = scores[suffix]
                common = {s for s in smi if all(isinstance(a.get(s),(int,float)) and math.isfinite(a[s])
                                               for a in (stock,cf,ice_arm))}
                stock = {s:stock[s] for s in common}
                cf = {s:cf[s] for s in common}
                def score(gl_arm):
                    other = gl_arm if label=='solo' else {s:ice_arm[s] for s in common}
                    order = same_formula_isomer_rerank(row,other,gl_arm,.25,False)
                    return rr(row['keys'],row['truth'],order)
                rr_pairs.append((score(stock),score(cf)))
            results.append((*rr_pairs[0],rr_pairs[1][1]))
            stock_blinds[label].append(rr_pairs[1][0])
    for label,results in values.items():
        report('M42_GLCF','M41_174','cf_vs_stock_'+label,results,
               available=174,stock_blind=f'{np.mean(stock_blinds[label]):.6f}',checkpoint_sha256=sha(best))
