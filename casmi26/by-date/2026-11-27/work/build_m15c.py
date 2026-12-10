import ast,json
from pathlib import Path
g=Path('casmi26_gold');d=g/'m15c';d.mkdir(exist_ok=True)
script='PANEL_REFERENCE='+repr(json.loads(Path('work/m15c_panel_ref.json').read_text()))+chr(10)+(g/'scripts/m15c.py').read_text()
ast.parse(script)
src='''import os, subprocess, sys
from pathlib import Path
p=Path('/tmp/casmi26_m15c.py')
p.write_text('''+repr(script)+''')
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4')
with subprocess.Popen([sys.executable,'-u',str(p)],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,env=env) as job:
    for line in job.stdout:
        if line.startswith('M15C|'):
            print(line.rstrip(),flush=True)
    rc=job.wait()
    if rc:
        print(f'M15C|PROCESS|ERROR|exit={rc}',flush=True)
'''
ast.parse(src)
name='casmi26-m15c-feas-and-2step'
nb=dict(cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=src.splitlines(True))],metadata=dict(kernelspec=dict(display_name='Python 3',name='python3',language='python')),nbformat=4,nbformat_minor=4)
(d/'notebook.ipynb').write_text(json.dumps(nb),encoding='utf8')
m=json.loads((g/'m10/kernel-metadata.json').read_text())
m.update(id='krishnaanchal/'+name,title=name,enable_gpu=False,dataset_sources=m['dataset_sources']+['ishankarnick/casmi26-vt0','ishankarnick/casmi26-vtlp'],kernel_sources=['krishnaanchal/casmi-fpnet-v2-holdout'])
(d/'kernel-metadata.json').write_text(json.dumps(m))


