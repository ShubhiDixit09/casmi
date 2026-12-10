ice_pkg=_q1_physics['ice']
gl_pkg=_q1_physics['gl']
site=WORK/'q2_ice_site'
v4g_requests={'iceberg':[], 'glacier':[]}
request_meta={}
fiora_requests={}
for index,((q,blind),rows) in enumerate(groups.items(),1):
    order=BASE[q]
    counts=Counter(formula(s) for s in order if formula(s))
    candidates=[s for s in order if counts[formula(s)]>=2]
    inputs=[physics_spectrum(r) for r in rows]
    real_h=any(s['mode']=='positive' and s['adduct']=='[M+H]+' for s in inputs)
    for row,spec in zip(rows,inputs):
        request_id=f'{q}/{int(blind)}/{int(row.q2_sid)}'
        request_meta[request_id]=(q,blind,row)
        if candidates and spec['mode']=='positive':
            v4g_requests['iceberg'].append(dict(mid=request_id,cands=candidates,spectra=[spec]))
            gl_spec=(spec if spec['adduct']=='[M+H]+' else None) if real_h else _fw_proxy(spec)
            if gl_spec is not None:
                v4g_requests['glacier'].append(dict(mid=request_id,cands=candidates,spectra=[gl_spec]))
        if spec['adduct']=='[M-H]-' and spec['mode']=='negative':
            ces=finite_list(row.collision_energy_ev)
            ces=[round(v/5)*5 for v in ces if v>0] or [20,40,60]
            fiora_requests[request_id]=dict(smiles=candidates or order,spec=dict(mz=spec['mz'],it=spec['it'],ce=sorted(set(ces))[:3]))
    if index%25==0:
        print(f'Q2_PROGRESS|phase=physics_plan|groups={index}/{len(groups)}',flush=True)

def exec_budget():
    left=int(LIMIT-time.monotonic())-60
    if left<=0:
        raise TimeoutError('Q2 budget exhausted')
    return left

def run_v4g(channel,pkg,short):
    requests=v4g_requests[channel]
    if not requests:return
    script=WORK/f'q2_{short}_runner.py'
    script.write_text(patch_v4g_runner(pkg/(short+'_runner.py')))
    inp=WORK/f'q2_{short}_requests.json';out=WORK/f'q2_{short}_out.json'
    inp.write_text(json.dumps(requests,allow_nan=False))
    remaining=exec_budget()
    args=[sys.executable,str(script),str(pkg),str(inp),str(out),'--device','cuda','--site',str(site),
          '--any-rdkit','--threads','4','--budget',str(remaining-10),'--chunk-jobs','700']
    if short=='gl':
        args+=['--wheels',str(runtime_ice/'wheels')]
    subprocess.run(args,check=True,timeout=remaining)
    receipt=json.loads(Path(str(out)+'.meta.json').read_text())
    if receipt['status']!='ok' or receipt.get('errors'):
        raise RuntimeError(f'{channel} incomplete: {receipt}')
    for req,values in json.loads(out.read_text()).items():
        q,blind,row=request_meta[req]
        for candidate,pair in values.items():
            native,cosine=pair if pair is not None else (None,None)
            add_raw(q,blind,'spectrum',channel,candidate,native=native,cosine=cosine,entropy=native,row=row)
    write_cache()

with _ig_TD(prefix='q2-ice-compat-',dir=str(WORK)) as stage:
    runtime_ice=Path(stage)
    _v9_stage_ice_pkg(str(ice_pkg),stage,'/kaggle/input')
    run_v4g('iceberg',runtime_ice,'ice')
    run_v4g('glacier',gl_pkg,'gl')
if fiora_requests:
    script=WORK/'q2_fiora_worker.py'
    script.write_text(patch_fiora_worker(FIORA_SOURCE))
    inp=WORK/'q2_fiora_requests.json';out=WORK/'q2_fiora_out.json'
    inp.write_text(json.dumps(fiora_requests,allow_nan=False))
    remaining=exec_budget()
    env=dict(os.environ,M50_DEVICE='cuda')
    subprocess.run([sys.executable,str(script),str(inp),str(out),str(time.time()+remaining-5)],
                   env=env,check=True,timeout=remaining)
    values=json.loads(out.read_text())['scores']
    if set(values)!=set(fiora_requests):
        raise RuntimeError('FIORA capture ended before all requests completed')
    for req,predictions in values.items():
        q,blind,row=request_meta[req]
        for candidate,pair in zip(fiora_requests[req]['smiles'],predictions,strict=True):
            cosine,entropy=pair if pair is not None else (None,None)
            add_raw(q,blind,'spectrum','fiora',candidate,native=cosine,cosine=cosine,entropy=entropy,row=row)
    write_cache()
print(f'Q2_RAW_CACHE_PASS|rows={len(RAW)}|path={RAW_PATH}',flush=True)

