import ast, subprocess, sys, tempfile
from pathlib import Path
p=Path('work/exec150-runtime-tail.py')
s=p.read_text()
s=s.replace("    source='import json as _diag_json\\n_diag_path='+repr(str(capture))+'\\n'+source", """    doc=ast.parse(source).body[0]
    assert isinstance(doc,ast.Expr) and isinstance(doc.value,ast.Constant) and isinstance(doc.value.value,str)
    lines=source.splitlines(keepends=True)
    lines.insert(doc.end_lineno,'import json as _diag_json\\n_diag_path='+repr(str(capture))+'\\n')
    source=''.join(lines)
    assert ast.get_docstring(ast.parse(source))""")
s='import ast\nimport threading\n'+s
s=s.replace('mid,sm,scan,ad,ce,prec,om,op,pm,pp,score=json.loads(line)','mid,sm,scan,ad,ce,prec,om,op,pm,pp,score=json.loads(line)')
s=s.replace('def read_capture(path,precursors):','def read_capture(path,precursors,request_meta):')
s=s.replace('        precursors[mid,scan]=prec','        mid,sid=request_meta[mid]\n        scan=sid\n        precursors[mid,scan]=prec')
idx=s.index('def run_diagnostics():')
base=Path('casmi26_gold/np234_timstof_cache_gpu/notebook.ipynb')
import json
cells=json.loads(base.read_text(encoding='utf8'))['cells']
tree=ast.parse(next(''.join(c['source']) for c in cells if 'def physics_spectrum(row):' in ''.join(c['source'])))
code=next(''.join(c['source']) for c in cells if 'def physics_spectrum(row):' in ''.join(c['source']))
helpers='\n\n'.join(ast.get_source_segment(code,n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('finite_list','physics_spectrum'))
s=s[:idx]+helpers+'''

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
            print('\\n'.join(stream.splitlines()[-30:]),flush=True)
        receipt.check_returncode()
    assert peak,'GPU telemetry unavailable'
    return max(peak)

'''+s[idx:]
a=s.index('    spec=importlib.util')
b=s.index("    assert records,",a)
s=s[:a]+'''    req={f'{panel}:{q}':value[0] for (panel,q),value in items.items()}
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
                        if key in cached and value is not None:errors.append(abs(value-cached[key]))
                if label=='warmup':
                    elapsed=time.monotonic()-model_start
                    print(f'DIAG_WARMUP|model={model}|mols=10|elapsed_s={elapsed:.2f}|est_total_min={elapsed*len(ordered)/600:.2f}|peak_vram_mib={peak}',flush=True)
                max_diff=max(errors,default=float('nan'))
                print(f'DIAG_NATIVE_PARITY|model={model}|batch={label}|n={len(errors)}|median_abs_diff={np.median(errors) if errors else np.nan}|max_abs_diff={max_diff}|peak_vram_mib={peak}',flush=True)
                if label=='warmup':
                    if not errors:print('DIAG_PARITY_KEYS',sample,list(k for k in cached if k[-1]==channel)[:5],flush=True)
                    assert len(errors)>=10 and max_diff<=1e-3,(model,len(errors),max_diff)
                    if max_diff>1e-4:print('DIAG_PARITY_WITHIN_FP16_TOLERANCE',model,flush=True)
                prec={}
                records=[row for row in records if row['model']!=model]
                for mid,metrics in contrast_table(read_capture(cap,prec,request_meta),prec,req).items():
                    tag,q=id_map[mid]
                    _,margin,swap_rr=items[tag,q]
                    records.append(dict(panel=tag,q=q,model=model,smiles_a=req[mid][0],smiles_b=req[mid][1],
                                        margin=margin,swap_rr=swap_rr,**metrics))
                if records:save_cache(records)
'''+s[b:]
s=s.replace('    evaluate(records)','    print("DIAG_SYMMETRY_PASS",flush=True)\n    evaluate(records)')
p.write_text(s,encoding='utf8')
