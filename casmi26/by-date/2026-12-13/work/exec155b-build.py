import ast,json,re
from pathlib import Path
P=Path
n=json.loads(P('work/reserve-remote/casmi26-multispectrum-reserve.ipynb').read_text())
orig=''.join(n['cells'][0]['source'])
other=json.loads(P('casmi26_gold/m76_q2_clean_ablation_gpu/notebook.ipynb').read_text(encoding='utf8'))
s=next(''.join(c['source']) for c in other['cells'] if c.get('id')=='neural')
f=next(x for x in ast.parse(s).body if isinstance(x,ast.FunctionDef) and x.name=='capture_neural')
f=ast.get_source_segment(s,f)
a=f.index("        _v11_cv_hits")
b=f.index('        _test_df=frame')
f=f[:a]+'''        def _identify(smi):
            mol=_ig_Chem.MolFromSmiles(smi) if smi else None
            return (_ig_Chem.MolToInchiKey(mol)[:14],rdMolDescriptors.CalcMolFormula(mol)) if mol is not None else ('','')
        _v10_ckpts = _v10_hits + _v10_cv_hits
        for bundle in _q1_mounts.values():
            _ig_sys.path.insert(0,str(bundle))
        import magma_v2_kit as _mk, v6_phys_kit as _v6k, v7_xinst_kit as _v7k
        import v7_crossphys_kit as _v7c, v9_fwdfrag_kit as _v9k, v10_fwdfrag_kit as _v10k
'''+f[b:]
a=f.index('        _q1_tick=_ig_time.monotonic()\n        try:\n            # 3D.')
f=f[:a]+'''        return dict(v10=_v10_out,v9=_v9_out,v7_crossphys=_cp_out)
    finally:
        print('PLAY2B_NEURAL_STAGE',_audit,flush=True)
'''
pins=re.findall(r'Q2_NEURAL_SHA256\|bundle=([^|]+)\|file=([^|]+)\|sha256=([a-f0-9]{64})',P('work/exec109c-q2.log').read_text())
pins=[x for x in pins if not x[0].startswith('v11')]
assert len(pins)==5,pins
pre='''
from pathlib import Path
import sys, subprocess, hashlib, time, signal
def stop_deadline(*args):
    raise TimeoutError('PLAY2B 3-hour hard deadline')
signal.signal(signal.SIGALRM,stop_deadline)
signal.alarm(10800)
root=Path('/kaggle/input')
abi=f'cp{sys.version_info.major}{sys.version_info.minor}'
wheel,=[p for p in root.rglob(f'rdkit-2026.3.3-{abi}-{abi}-*x86_64.whl') if 'rdkit-2026-3-3-wheel' in p.parts and 'dmitriigluzdov' not in p.parts]
subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps',str(wheel)],check=True)
from rdkit import rdBase
assert rdBase.rdkitVersion=='2026.03.3'
_q1_mounts={}
for bundle,name,sha in __PIN_LIST__:
    slug='casmi26-scorer-'+bundle
    choices=[root/slug,root/'datasets'/'jnliang'/slug]
    mount,=[p for p in choices if p.is_dir()]
    _q1_mounts[bundle]=mount
    with (mount/name).open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==sha
print('PLAY2B_PINS_PASS|checkpoints=5',flush=True)
'''.replace('__PIN_LIST__',repr(pins))
# Original generator is preserved except its duplicate wheel installation, replaced by the pinned bootstrap.
start=orig.index('wheels=[p for p')
end=orig.index("sys.path.insert(0,str(one('fpnet.py'",start)
orig=orig[:start]+orig[end:]
# Retain exact selected input rows for the neural scorer, with original collision energies and polarity.
orig=orig.replace('items=[]; queries={}','items=[]; queries={}; source_scans={}')
orig=orig.replace('        usable.append((len(mz),ad,neutral,item))','        usable.append((len(mz),ad,neutral,item,row))')
orig=orig.replace('for _,ad,m,item in usable:','for _,ad,m,item,row in usable:')
orig=orig.replace('items.append(item);seen.add(sig)','source_scans[len(items)]=row;items.append(item);seen.add(sig)')
support='''
import sys as _ig_sys, time as _ig_time, math as _ig_math
from pathlib import Path as _ig_Path
import numpy as _ig_np, torch as _ig_torch
from rdkit import Chem as _ig_Chem
from rdkit.Chem import rdMolDescriptors
from collections import defaultdict as _ig_dd
from functools import lru_cache
'''
P('work/exec155b-parts.json').write_text(json.dumps([n,pre,orig,support+f]))


