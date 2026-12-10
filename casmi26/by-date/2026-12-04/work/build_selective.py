import ast,json
from pathlib import Path
r=Path('casmi26_gold')
d=r/'selective_override'
s=(r/'scripts/m15d.py').read_text()
t=ast.parse(s)
parts=[ast.get_source_segment(s,x) for x in t.body if isinstance(x,ast.FunctionDef) and x.name in {'load_queries','panel_lists','fingerprint','truth_rank','main'}]
source='import functools,json,subprocess,sys\nfrom pathlib import Path\nimport pandas as pd\nimport numpy as np\nROOT=Path("/kaggle/input")\nMODES=("structure_removed_from_pool","structure_in_pool_no_reference","reference_in_other_libraries")\n'+ '\n\n'.join(parts)
source=source.replace('        mz,it = peaks(r)','        mz,it = pm,pi')
source=source[:source.index('    emit(\'COVERAGE\'')]+"""    global known_smiles
    known_smiles=dict(zip(PK,PS))
    known_smiles={k:known_smiles.get(v) for k,v in KEYMAP.items()}
    study()
"""
source=source.replace('from casmi.derive import derive,matching_transforms','')
source=source.replace('def fingerprint(s):','@functools.lru_cache(maxsize=10000)\ndef fingerprint(s):')
study=(d/'study.py').read_text()
study=study.replace('from rdkit.Chem.Scaffolds import MurckoScaffold','').replace('def study():','def study():\n    from rdkit.Chem.Scaffolds import MurckoScaffold')
source+='\n'+(d/'override.py').read_text()+'\n'+study+'\nmain()\n'
compile(source,'override','exec')
nb=dict(nbformat=4,nbformat_minor=4,metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3')),cells=[dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=source.splitlines(True))])
(d/'notebook.ipynb').write_text(json.dumps(nb))
m=json.loads((r/'m15d/kernel-metadata.json').read_text())
m.update(id='krishnaanchal/casmi26-selective-override-cv',title='casmi26-selective-override-cv')
(d/'kernel-metadata.json').write_text(json.dumps(m))
