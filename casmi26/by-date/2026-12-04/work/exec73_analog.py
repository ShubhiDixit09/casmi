import json
from pathlib import Path
src=Path('work/exec73-analog-v4')
d=Path('casmi26_gold/m54_cc0_analog_15f_cpu')
m=json.loads((src/'kernel-metadata.json').read_text())
n=json.loads((src/m['code_file']).read_text(encoding='utf8'))
s=''.join(n['cells'][1]['source'])
a=s.index('    parts = []')
b=s.index('    table = pd.concat(parts',a)
s=s[:a]+"""    from concurrent.futures import ThreadPoolExecutor
    import signal
    began = time.monotonic()
    stop = min(began + 1200., M73_START + 1600.)
    rng = np.random.default_rng(73)
    rng_folds = [rng.permutation(val) for _, val in folds]
    blocked = [frozenset(map(int, val)) for _, val in folds]
    def task(fold, i):
        _, cand = generate(train_specs(i), blocked[fold])
        if cand is None:
            return None
        cand['target'] = (cand.ik14 == groups[i]).astype(int)
        cand['query'] = i
        cand['fold'] = fold
        return cand[['query','fold','target',*features]]
    parts = []
    def timed_out(signum, frame):
        raise TimeoutError('Analog feature extraction interrupted at its hard budget')
    old_handler = signal.signal(signal.SIGALRM, timed_out)
    signal.setitimer(signal.ITIMER_REAL, max(.01,stop-time.monotonic()))
    try:
        probe=[(f,int(rng_folds[f][i])) for i in range(4) for f in range(5)]
        with ThreadPoolExecutor(max_workers=1) as executor:
            for f,i in probe:
                row=task(f,i)
                if row is not None:parts.append(row)
        qps=20/max(time.monotonic()-began,.001)
        target=max(20,min(4000,int(qps*max(0.,stop-time.monotonic())*.78)+20))
        target=(target//5)*5
        print(f'M73_ANALOG_SPEED|qps={qps:.4f}|n_fit_cap={target}|eta_feature_s={(target-20)/qps:.1f}',flush=True)
        for i in range(4,target//5):
            if time.monotonic()>=stop-.5:break
            for f in range(5):
                row=task(f,int(rng_folds[f][i]))
                if row is not None:parts.append(row)
            if i%20==0:print(f'M73_ANALOG_PROGRESS|attempted={(i+1)*5}',flush=True)
    except TimeoutError as err:
        print(f'M73_ANALOG_PROGRESS|feature_guard={err}',flush=True)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0.)
        signal.signal(signal.SIGALRM,old_handler)
    if not parts:raise ValueError('No analog training features fit within the budget')
"""+s[b:]
# Same held-out feature table supplies final refit. Avoid a second full-library pass.
a=s.index('    # Refit on leave-one-molecule-out')
b=s.index('    for p in (oof_path',a)
s=s[:a]+"""    model.booster_.save_model(str(full_path))
    manifest = dict(features=features,holdout_overlap=0,training_structures=int(table['query'].nunique()),
                    insertion_threshold=-1,refit_scope='bounded five-fold feature table',files={})
"""+s[b:]
s=s.replace("    for k in sorted(keys):","    for k in sorted(keys):\n        if time.monotonic()-M73_START>=2050:raise TimeoutError('Mandatory 338-query evaluation exceeded wall allowance')",1)
s=s.replace("(WORK/'manifest.json').write_text(json.dumps(manifest,indent=2))","(WORK/'manifest.json').write_text(json.dumps(manifest,indent=2))\n    for name,meta in manifest['files'].items():print(f'M54_ANALOG15|SHA|file={name}|sha256={meta[\"sha256\"]}',flush=True)")
s="M73_START=time.monotonic()\n"+s
s=s.replace('from concurrent.futures import ThreadPoolExecutor\n    import signal','import signal').replace("        with ThreadPoolExecutor(max_workers=1) as executor:\n            for f,i in probe:\n                row=task(f,i)\n                if row is not None:parts.append(row)","        for f,i in probe:\n            row=task(f,i)\n            if row is not None:parts.append(row)")
compile(s,'<analog v5>','exec')
n['cells'][1]['source']=s
(d/'notebook.ipynb').write_text(json.dumps(n,ensure_ascii=False),encoding='utf8')
m.pop('id_no',None)
m['code_file']='notebook.ipynb'
(d/'kernel-metadata.json').write_text(json.dumps(m),encoding='utf8')
print('ANALOG_V5_COMPILE_PASS')
