import ast
import json
from pathlib import Path
g=Path('casmi26_gold')
p=g/'play2b_np234_m76_guard_gpu'
nb=json.loads((p/'notebook.ipynb').read_text(encoding='utf-8'))
src=[''.join(c['source']) for c in nb['cells']]
boot=src[0][src[0].index('from pathlib'):src[0].index('_q1_mounts=')]+src[0][src[0].index('import json'):]
boot=boot.replace('hashlib, time, signal','hashlib, signal').replace('GUARD 90-minute','EXTLIB 30-minute').replace('signal.alarm(5400)','signal.alarm(1800)')
metadata=json.loads((g/'fiora_pos_probe_gpu/kernel-metadata.json').read_text())
metadata.update(id='krishnaanchal/casmi26-extlib-ms2-bench-cpu',title='casmi26-extlib-ms2-bench-cpu',enable_gpu=False)
metadata['competition_sources']=['enveda-CASMI26-molecule-id-mass-spectra']
metadata['dataset_sources']=metadata['dataset_sources'][:2]+['senanuretin/casmi26-massbank-cc0-202603','samartalwar/casmi-2026-spectral-library-massbankharmonized','aryanawasthiteykik/casmi26-gnps-community-cc0']
metadata['kernel_sources']=metadata['kernel_sources'][:3]
logic=Path('work/exec164-logic.py').read_text(encoding='utf-8')
sources=[boot,src[2],src[3],logic]
for code in sources:
 compile(code,'<cell>','exec')
fixture=ast.Module(body=[n for n in ast.parse(logic).body if isinstance(n,ast.FunctionDef) and n.name in ('cosine','insert','selftest')],type_ignores=[])
scope={}
exec(compile(fixture,'<fixture>','exec'),scope)
scope['selftest']()
out=g/'extlib_ms2_bench_cpu'
out.mkdir(exist_ok=True)
nb['cells']=[dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.splitlines(True)) for s in sources]
(out/'notebook.ipynb').write_text(json.dumps(nb,indent=1)+'\n',encoding='utf-8')
(out/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
Path('work/exec164-check.py').write_text('\n\n'.join(sources),encoding='utf-8')
