import ast
import json
from pathlib import Path
import re

root = Path('casmi26_gold')
base = root / 'm54_formula_clean_v4'
dest = root / 'm54_cc0_analog_15f_cpu'
dest.mkdir(exist_ok=True)

def read(path):
    return path.read_text(encoding='utf-8-sig')

def dump(name, data):
    (dest/name).write_text(json.dumps(data, ensure_ascii=True, indent=1), encoding='utf-8')

notebook = json.loads(read(base/'notebook.ipynb'))
metadata = json.loads(read(base/'kernel-metadata.json'))
slug = 'casmi26-m54-cc0-analog-15f-cpu'
metadata.update(id='krishnaanchal/'+slug, title=slug)
preflight = notebook['cells'][0]['source'].replace("'torch','numpy','pandas','pyarrow'","'torch','numpy','pandas','pyarrow','numba','lightgbm','sklearn'")
analog = root/'audit_0520'/'ozertuu_analog'
core = read(analog/'analog_core.py').split('# ---- FPNet fingerprint agreement')[0]
core = core.replace('s == exclude_struct or', 's in excluded or')
core = core.replace('    smass = lib.structs.mass.to_numpy()', '    excluded = {exclude_struct} if isinstance(exclude_struct, int) else exclude_struct\n    smass = lib.structs.mass.to_numpy()')
core = re.sub(r'def ik14\(smi: str\):.*?(?=\ndef generate_candidates)', '''from functools import lru_cache
from rdkit.Chem.MolStandardize import rdMolStandardize

_tautomer = rdMolStandardize.TautomerEnumerator()

@lru_cache(maxsize=120000)
def ik14(smi: str):
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToInchiKey(_tautomer.Canonicalize(m))[:14] if m is not None else None

''', core, flags=re.S)
modules = {'analog_core':core, 'analog_gen':read(analog/'analog_gen.py'),
           'frag_rescore':read(root/'sub_c2_vt_frnet'/'run'/'frag_rescore.py')}
loader = ['def install_analog_sources():',
          '    folder = WORK / "m54_analog_sources"',
          '    folder.mkdir(exist_ok=True)',
          '    sys.path.insert(0,str(folder))']
for name, code in modules.items():
    compile(code,name+'.py','exec')
    loader.append(f'    (folder/{(name+".py")!r}).write_text({code!r},encoding="utf-8")')
src = notebook['cells'][1]['source']
src = src.replace('deadline = START + 240','deadline = START + 3000')
src = src.replace('    formula_cv(records,keys,identity,spectra_cache)',
                  '    install_analog_sources()\n    analog_cv(records,keys,identity,spectra_cache,hold_canonical)')
selected = {'as_spec','pair_score','producer'}
declarations = ast.parse(src)
# Keep only the Fold0/VT producer and functions called on its normal path.
lines = src.splitlines()
for item in reversed(declarations.body):
    if isinstance(item, ast.FunctionDef) and item.name not in selected:
        first = min([item.lineno] + [d.lineno for d in item.decorator_list])
        del lines[first-1:item.end_lineno]
src = '\n'.join(lines)
# Remove the unused smoke-only branch which referred to VT parent evidence.
src = re.sub(r"(?ms)^        if MAX_QUERIES and ad=='\[M-H\]-' and '-' not in covered_signs:.*?(?=^        order=sorted)",'',src)
src = src.replace('covered_ids=set()', '\n'.join(loader)+'\n\n'+read(root/'scripts'/'m54_analog15.py')+'\n\ncovered_ids=set()')
notebook['cells'][0]['source']=preflight
notebook['cells'][1]['source']=src
for i, cell in enumerate(notebook['cells']):
    tree=ast.parse(cell['source'])
    if any(isinstance(node,ast.Assert) for node in ast.walk(tree)):
        raise ValueError(f'Bare assert in cell {i}')
    compile(tree,f'cell{i}','exec')
    cell['outputs']=[]
    cell['execution_count']=None
dump('notebook.ipynb',notebook)
dump('kernel-metadata.json',metadata)
print('PASS', (dest/'notebook.ipynb').stat().st_size)
