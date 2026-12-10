import ast,json
from pathlib import Path
g=Path('casmi26_gold'); d=g/'m15d'; d.mkdir(exist_ok=True)
prev=(g/'scripts/m15c.py').read_text()
wanted={'mcos','zn','unpack','peaks','collect','mass_analogs'}
base=[]
for node in ast.parse(prev).body:
 if isinstance(node,ast.FunctionDef) and node.name in wanted:
  base.append(('@njit\n' if node.name=='mcos' else '')+ast.get_source_segment(prev,node))
s=(g/'scripts/m15d.py').read_text()
script=s.replace('def emit','\n\n'.join(base)+'\n\ndef emit',1)
ast.parse(script)
src='''import os, subprocess, sys
from pathlib import Path
p=Path('/tmp/casmi26_m15d.py')
p.write_text('''+repr(script)+''')
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4')
with subprocess.Popen([sys.executable,'-u',str(p)],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,env=env) as job:
    for line in job.stdout:
        if line.startswith('M15D|'):
            print(line.rstrip(),flush=True)
    rc=job.wait()
    if rc:
        print(f'M15D|PROCESS|ERROR|exit={rc}',flush=True)
'''
ast.parse(src)
name='casmi26-m15d-2step-net-audit'
nb=dict(cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=src.splitlines(True))],metadata=dict(kernelspec=dict(display_name='Python 3',name='python3',language='python')),nbformat=4,nbformat_minor=4)
(d/'notebook.ipynb').write_text(json.dumps(nb),encoding='utf8')
m=json.loads((g/'m10/kernel-metadata.json').read_text())
m.update(id='krishnaanchal/'+name,title=name,enable_gpu=False)
(d/'kernel-metadata.json').write_text(json.dumps(m))

