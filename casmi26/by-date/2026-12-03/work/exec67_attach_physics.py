def attach_physics(records, ice_req, gl_req, fiora_req, device, deadline):
    import inspect
    import ast
    site=str(WORK/'m50_ice_site')
    _claw_preseed_site(str(ICE),site)

    def simulate(pkg, name, queries, checkpoint=None):
        if not queries:
            return {}
        mounted=pkg/(name+'_runner.py')
        src=mounted.read_text()
        # Preserve model loading, jobs and offline setup. Change only the
        # per-spectrum summary to keep the cosine and matched peak fraction.
        fn=next(node for node in ast.parse(src).body
                if isinstance(node,ast.FunctionDef) and node.name=='score_molecule')
        lines=src.splitlines(keepends=True)
        block=''.join(lines[fn.lineno-1:fn.end_lineno])
        block=block.replace('s = entropy_sim(qm, qp, pm, pp, TOL, PPM)','s = pair_score(qm, qp, pm, pp)')
        block=block.replace('if np.isfinite(s):','if np.isfinite(s).all():')
        block=block.replace('float(np.mean(sims))','np.mean(sims,axis=0).tolist()')
        if 's = pair_score(' not in block or 'axis=0' not in block:
            raise ValueError(f'path={mounted} got=unsupported scoring source expected=verified runner layout')
        lines[fn.lineno-1:fn.end_lineno]=[(PAIR_SOURCE+'\n'+block).replace('POWER, ENTW)','POWER, False)')]
        src=''.join(lines).replace('POWER, ENTW)','POWER, False)')
        runner=WORK/f'm50_{name}.py'
        runner.write_text(src)
        inp,out=WORK/f'm50_{name}_in.json',WORK/f'm50_{name}_out.json'
        inp.write_text(json.dumps(queries,allow_nan=False))
        budget=min(175 if name=="ice" else 85,max(1,deadline-time.monotonic()-20)) if MAX_QUERIES else max(1,(deadline-time.monotonic()-120)/3)
        args=[sys.executable,str(runner),str(pkg),str(inp),str(out),'--device',device,'--site',site,
              '--any-rdkit','--budget',str(budget),'--threads','4','--chunk-jobs','6' if MAX_QUERIES else '48']
        if name=='gl':
            args += ['--wheels',str(ICE/'wheels')]
            if checkpoint:
                args += ['--ckpt',str(checkpoint)]
        subprocess.run(args,check=True,timeout=budget+20)
        return json.loads(out.read_text())

    ice=simulate(ICE,'ice',ice_req)
    gl=simulate(GLACIER,'gl',gl_req)
    extra=list(ROOT.rglob('glacier_cf_best.pt'))
    gl_cf={}
    if extra:
        pin_cf=os.environ.get('GLACIER_CF_SHA256')
        if len(extra)!=1 or not pin_cf:
            raise ValueError(f'path={extra} got={pin_cf} expected=one CF checkpoint and explicit SHA256')
        pin(extra[0],pin_cf)
        gl_cf=simulate(GLACIER,'gl',gl_req,extra[0])
    ff={}
    if fiora_req:
        inp,out=WORK/'m50_fiora_in.json',WORK/'m50_fiora_out.json'
        w=WORK/'m50_fiora_worker.py'
        w.write_text(FIORA_WORKER)
        inp.write_text(json.dumps(fiora_req,allow_nan=False))
        budget=min(95,max(1,deadline-time.monotonic()-20)) if MAX_QUERIES else max(1,deadline-time.monotonic()-100)
        env=dict(os.environ,FIORA_RUNTIME_DIR=str(FIORA),
                 FIORA_RUNTIME_MANIFEST_SHA='9fe12a1b8bcd3aad20916a607e7d6bd652dc3b49fa9a5210cb472d75ede45566',
                 FIORA_FT_CHECKPOINT=str(FIORA_FT),M50_DEVICE=device)
        subprocess.run([sys.executable,str(w),str(inp),str(out),str(time.time()+budget)],check=True,timeout=budget+12,env=env)
        ff=json.loads(out.read_text())['scores']
    offsets={}
    for row in records:
        mid,sm=row['query_id'],row['smiles']
        i=offsets.get(mid,0)
        offsets[mid]=i+1
        for prefix,suffix in (('',''),('blind_','_blind')):
            key=mid+suffix
            fields={'ice':ice.get(key,{}).get(sm),'glacier':gl.get(key,{}).get(sm),
                    'fiora':ff[key][i] if key in ff else None}
            if extra:
                fields['glacier_cf']=gl_cf.get(key,{}).get(sm)
            for field, pair in fields.items():
                row[prefix+field+'_cos'],row[prefix+field+'_match']=pair or (np.nan,np.nan)