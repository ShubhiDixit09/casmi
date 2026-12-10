import ast,json,sys
from pathlib import Path
g=Path('casmi26_gold');scripts=g/'scripts'
preflight=sys.argv[1]=='200'
steps=int(sys.argv[1])
name='casmi-fpnet-simnp-preflight' if preflight else 'casmi-fpnet-simnp-holdout'
target=g/('m14_preflight' if preflight else 'm14_full')
target.mkdir(exist_ok=True)
base=Path('work/m11meta/train_fpnet.py').read_text()
ext=(scripts/'m14_extension.py').read_text()
if not preflight:
    ext+='\n'+(scripts/'m14_eval.py').read_text()
def replace(a,b):
    global base
    assert base.count(a)==1,a
    base=base.replace(a,b,1)
replace('G = {}','G = {}\n\n'+ext)
replace("    rng = np.random.default_rng(12345)\n    sets = {name: eval_groups(D, names, args.eval_groups, rng) for name, names in\n            (('hold', ['hold']), ('np', ['np']), ('train', ['train']))}\n    log({k: len(v) for k, v in sets.items()}, 'train spectra', len(D.tr))","    rng = np.random.default_rng(12345)\n    G['SIM'] = Simulated(D)\n    if PREFLIGHT: quantiles()")
replace("    q = mp.get_context('fork').Queue(maxsize=64)\n    procs = [mp.get_context('fork').Process(target=worker, args=(w, q), daemon=True) for w in range(args.workers)]","    ctx = mp.get_context('fork')\n    q = ctx.Queue(maxsize=8)\n    real_q = ctx.Queue(maxsize=8)\n    procs = [ctx.Process(target=sim_worker,args=(w,q if w<args.workers-2 else real_q,w<args.workers-2),daemon=True) for w in range(args.workers)]")
replace("    PFP = D.PFP.to(dev); ELEM = D.elem.to(dev)","    assert torch.cuda.device_count()==2, f'expected 2 T4 GPUs, got {torch.cuda.device_count()}'\n    PFP = torch.cat((D.PFP,torch.from_numpy(np.array(G['SIM'].fp)))).to(dev)\n    ELEM = torch.cat((D.elem,torch.from_numpy(np.array(G['SIM'].el)))).to(dev)")
replace("    decay = [p for n, p in model.named_parameters()", "    model = torch.nn.DataParallel(model,device_ids=[0,1])\n    evaluation = None if PREFLIGHT else Evaluation(D,PFP)\n    loss1 = float('nan')\n    decay = [p for n, p in model.named_parameters()")
replace("        arrs, pos, negs = q.get()", "        arrs, pos, negs = (q if step<int(.8*args.max_steps) else real_q).get(timeout=90)")
replace("        if not math.isfinite(vals['loss']):\n            log('non-finite loss at step', step); break","        if step==1: loss1 = vals['loss']\n        if not math.isfinite(vals['loss']):\n            raise RuntimeError(f'non-finite loss at step {step}')")
start=base.index('        if step % args.eval_every == 0:')
end=base.index('\n\nif __name__',start)
base=base[:start]+'''        if evaluation is not None and (step % 15000 == 0 or step == int(.8*args.max_steps)):
            evaluation.run(model,step)
    try:
        if PREFLIGHT:
            preflight_check(model,step,loss1,vals['loss'],t0)
        else:
            evaluation.run(model,step,final=True)
            digest = save_model(model,RUN/'fpnet_simnp_final.pt',step)
            emit('CHECKPOINT','final',f'step={step}',f'sha256={digest}')
    finally:
        for p in procs:
            p.terminate()
            p.join(timeout=10)
'''+base[end:]
ast.parse(base)
prep=(scripts/'m14_prepare.py').read_text()
ast.parse(prep)
hours='1.0' if preflight else '5.15'
code='''import json,os,subprocess,sys,time
from pathlib import Path
start = time.monotonic()
prep,trainer=Path('/tmp/m14_prepare.py'),Path('/tmp/m14_train.py')
prep.write_text('''+repr(prep)+''')
trainer.write_text('''+repr(base)+''')
try:
    r=subprocess.run([sys.executable,str(prep)],capture_output=True,text=True)
    if r.returncode:
        raise RuntimeError((r.stderr.strip().splitlines() or ['prepare failed'])[-1])
    paths=json.loads(Path('/kaggle/working/work/m14_paths.json').read_text())
    args=['--code',paths['code'],'--run','/kaggle/working','--max_steps','''+repr(str(steps))+''',
          '--hours','''+repr(hours)+''','--bs','256','--workers','6','--holdout','hold,np,sim_hold']
    with subprocess.Popen([sys.executable,'-u',str(trainer),*args],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as p:
        last=''
        for line in p.stdout:
            if line.startswith('M14|'):
                print(line.rstrip(),flush=True)
            elif line.strip():
                last=line.strip()
        if p.wait():
            raise RuntimeError(last)
except Exception as exc:
    print('M14|ERROR|'+type(exc).__name__+'|'+str(exc).replace('\\n',' ')[:200],flush=True)
finally:
    print(f'M14|RUNTIME|{time.monotonic()-start:.2f}s',flush=True)
'''
ast.parse(code)
m=json.loads((g/'m11/kernel-metadata.json').read_text())
m.update(id='krishnaanchal/'+name,title=name,dataset_sources=[s for s in m['dataset_sources'] if 'coconut-bank' not in s]+['ishankarnick/casmi26-vtlp'],
         kernel_sources=['krishnaanchal/casmi-fpnet-v2-holdout','krishnaanchal/casmi26-sim-coconut-corpus'])
(target/'kernel-metadata.json').write_text(json.dumps(m))
(target/'notebook.ipynb').write_text(json.dumps(dict(cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=code.splitlines(True))],metadata=dict(kernelspec=dict(display_name='Python 3',name='python3',language='python')),nbformat=4,nbformat_minor=4)),encoding='utf8')

