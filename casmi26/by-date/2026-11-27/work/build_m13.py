import ast,json
from pathlib import Path
g=Path('casmi26_gold'); scripts=g/'scripts'
ref=(scripts/'m12.py').read_text()
nodes={n.name:n for n in ast.parse(ref).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
head=ref[:ref.index('def emit')].replace("'[M12", "'[M13")
base=head+'\n\n'.join(ast.get_source_segment(ref,nodes[n]) for n in ('emit','DataOnly','parse','coco_record','targets')).replace('M12|','M13|')+'\n'
part=ref[ref.index('        tag =',ref.index('try:\n    with contextlib')):ref.index('        ctx = mp.get_context',ref.index('try:\n    with contextlib'))]
setup=''.join(l[4:] for l in part.splitlines(True) if not l.startswith('        POOL_KEYS ='))
is_gpu=__import__('sys').argv[1]=='gpu'
name='casmi26-sim-coconut-corpus' if is_gpu else 'casmi26-coco-extra-tier'
stage=(scripts/('m13_corpus.py' if is_gpu else 'm13_extra.py')).read_text()
worker=((scripts/'m11_sim_worker.py').read_text().split('smiles = json.loads',1)[0].replace('torch.cuda.device_count() == 2','torch.cuda.device_count() == 1').replace('expected 2 GPUs','expected 1 masked GPU')+(scripts/'m13_sim_worker.py').read_text()) if is_gpu else ''
payload='SIM_WORKER='+repr(worker)+'\n'+base+'\ntry:\n'+setup+''.join('    '+l+'\n' for l in stage.splitlines())+"except Exception as exc:\n    emit('ERROR',type(exc).__name__,str(exc).replace('\\n',' ')[:180],traceback.extract_tb(exc.__traceback__)[-1].lineno)\n"
ast.parse(payload)
code='''import subprocess, sys
from pathlib import Path
p=Path('/tmp/casmi26_m13.py')
p.write_text('''+repr(payload)+''')
with subprocess.Popen([sys.executable,'-u',str(p)],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True) as job:
    for line in job.stdout:
        if line.startswith('M13|'):
            print(line.rstrip(),flush=True)
    rc=job.wait()
    if rc:
        print(f'M13|PROCESS|ERROR|exit={rc}',flush=True)
'''
ast.parse(code)
dest=g/('m13_gpu' if is_gpu else 'm13_cpu'); dest.mkdir(exist_ok=True)
m=json.loads((g/'m12/kernel-metadata.json').read_text())
m.update(id='krishnaanchal/'+name,title=name,enable_gpu=is_gpu)
m['dataset_sources']=[s for s in m['dataset_sources'] if not s.endswith('/casmi26-vt0')]
if is_gpu:
    m['dataset_sources'].append('dmitriigluzdov/casmi26-fold-safe-fpnet')
    m['kernel_sources']=['krishnaanchal/casmi-fpnet-v2-holdout']
else:
    m['dataset_sources'].append('ishankarnick/casmi26-vtlp')
    m['competition_sources']=[]
(dest/'kernel-metadata.json').write_text(json.dumps(m))
(dest/'notebook.ipynb').write_text(json.dumps(dict(cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=code.splitlines(True))],metadata=dict(kernelspec=dict(display_name='Python 3',name='python3',language='python')),nbformat=4,nbformat_minor=4)),encoding='utf8')


