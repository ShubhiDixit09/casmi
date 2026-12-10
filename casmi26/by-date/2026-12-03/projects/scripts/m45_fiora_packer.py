import base64
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from shutil import copyfile

WHEELS = (
    'appdirs-1.4.4-py2.py3-none-any.whl',
    'lark-1.2.2-py3-none-any.whl',
    'pyteomics-4.7.5-py3-none-any.whl',
    'spectrum_utils-0.4.2-py3-none-any.whl',
    'torch_geometric-2.6.1-py3-none-any.whl',
    'treelib-1.7.1-py3-none-any.whl',
)

IMPORT_PROBE = """
import importlib.util, pickle, sys, types
import fiora
import fiora.visualization
sys.modules['fiora.visualization.spectrum_visualizer'] = types.ModuleType('fiora.visualization.spectrum_visualizer')
if importlib.util.find_spec('dill') is None:
    sys.modules['dill'] = pickle
from rdkit import rdBase
from torch_geometric.data import Batch
from fiora.GNN.FioraModel import FioraModel
from fiora.GNN.Losses import GraphwiseKLLoss
from fiora.GNN.SpectralTrainer import SpectralTrainer
from fiora.MOL.Metabolite import Metabolite
from fiora.MS.SimulationFramework import SimulationFramework
from treelib import Tree
assert rdBase.rdkitVersion == '2026.03.3'
"""


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def find_unique(name, slug):
    hits = [p for p in Path('/kaggle/input').rglob(name) if slug in p.parts]
    if len(hits)!=1:
        raise RuntimeError(f'Expected one {name} in {slug}, found {hits}')
    return hits[0]


def main():
    d = Path('/kaggle/working/fiora_runtime')
    source = d/'source'
    wheel_dir = d/'wheels'
    wheel_dir.mkdir(parents=True,exist_ok=False)
    for name, data in SOURCE_FILES.items():
        p = source/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(base64.b64decode(data))
    for name in WHEELS:
        copyfile(find_unique(name,'casmi26-fiora-os-v1'),wheel_dir/name)
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    wheels = [p for p in Path('/kaggle/input').rglob('rdkit-2026.3.3-*.whl')
              if 'rdkit-2026-3-3-wheel' in p.parts and tag in p.name]
    assert len(wheels)==1,wheels
    copyfile(wheels[0],wheel_dir/wheels[0].name)
    with tempfile.TemporaryDirectory(prefix='fiora_runtime_test_') as site:
        subprocess.run([sys.executable,'-m','pip','install','--quiet','--no-index',
                        '--no-deps','--target',site,*map(str,sorted(wheel_dir.glob('*.whl')))],
                       check=True,timeout=90)
        env = dict(os.environ,PYTHONPATH=os.pathsep.join([str(source),site]),PYTHONDONTWRITEBYTECODE='1')
        subprocess.run([sys.executable,'-c',IMPORT_PROBE],env=env,check=True,timeout=90)
    files = {p.relative_to(d).as_posix():dict(sha256=digest(p),bytes=p.stat().st_size)
             for p in sorted(d.rglob('*')) if p.is_file()}
    assert not any(Path(s).suffix.lower() in {'.pt','.pth','.ckpt'} for s in files)
    manifest = d/'manifest.json'
    manifest.write_text(json.dumps(dict(source_revision='21dc75bf10e76f807414dd2e7370d326fb8149a5',
                                         offline_import='PASS',files=files),indent=2))
    print(f'M45|PACK|offline_import=PASS|files={len(files)}|pt=0|sha256={digest(manifest)}',flush=True)


main()
