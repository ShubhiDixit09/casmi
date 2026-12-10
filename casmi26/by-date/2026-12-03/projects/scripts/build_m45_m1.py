import ast
import base64
import hashlib
import json
import sys
from pathlib import Path


def build(manifest_sha):
    root = Path('casmi26_gold')
    folder = root/'sub_m1_0512_fiora_h1n1'
    path = folder/'notebook.ipynb'
    notebook = json.loads(path.read_text())
    sources = [''.join(c['source']) for c in notebook['cells']]
    if '[preflight] ALL_MOUNTS_PASS' in sources[0]:
        del sources[0]
        del notebook['cells'][0]
        raise RuntimeError('Use the original M1 v1 source for this build')
    index, frozen_line = next((i,l) for i,s in enumerate(sources) for l in s.splitlines(keepends=True)
                              if l.strip().startswith('FROZEN_B64 ='))
    frozen = ast.literal_eval(frozen_line.split('=',1)[1].strip())
    assert hashlib.sha256(frozen.encode()).hexdigest()=='2a0cb5f621e46dd060d3035f8468166cdb4212d104abbf83d0dc7610511e83c3'
    sources[index] = sources[index].replace(frozen_line,'',1)
    vt_i = next(i for i,s in enumerate(sources) if "Path('/kaggle/working/_fiora_neg_worker.py')" in s)
    vt = sources[vt_i]
    worker_line = next(l for l in vt.splitlines() if l.startswith("Path('/kaggle/working/_fiora_neg_worker.py')"))
    worker = ast.literal_eval(ast.parse(worker_line).body[0].value.args[0])
    adapter_line = worker.splitlines()[0]
    adapter = ast.literal_eval(ast.parse(adapter_line).body[0].value)
    adapter = adapter.replace('def __init__(self, models, device="cpu", native_ops=True):',
                              'def __init__(self, params, checkpoint, device="cpu", native_ops=True):')
    lo = adapter.index('        models = Path(models)')
    hi = adapter.index('        model = FioraModel(params)',lo)
    adapter = adapter[:lo]+'        state = torch.load(checkpoint, map_location="cpu", weights_only=True)\n'+adapter[hi:]
    worker = worker.replace(adapter_line,'SOURCE='+repr(adapter),1)
    params = json.loads(Path('work/m07/models/fiora_OS_v1.0.0_params.json').read_text())
    lo = worker.index('wheel = next(')
    hi = worker.index('import fiora.visualization',lo)
    install = '''
asset = Path(os.environ['FIORA_RUNTIME_DIR'])
manifest = asset/'manifest.json'
with manifest.open('rb') as stream:
    assert hashlib.file_digest(stream,'sha256').hexdigest()==os.environ['FIORA_RUNTIME_MANIFEST_SHA']
import tempfile
site = tempfile.mkdtemp(prefix='fiora_runtime_')
wheels = sorted((asset/'wheels').glob('*.whl'))
assert wheels and any(f'cp{sys.version_info.major}{sys.version_info.minor}' in p.name for p in wheels)
subprocess.run([sys.executable,'-m','pip','install','-q','--no-index','--no-deps',
                '--target',site,*map(str,wheels)],check=True,timeout=90)
sys.path[:0] = [str(asset/'source'),site]
'''
    worker = worker[:lo]+install+worker[hi:]
    start = worker.index("best=next(")
    end = worker.index('\n',start)
    worker = worker[:start]+"best=Path(os.environ['FIORA_FT_CHECKPOINT'])"+worker[end:]
    old = "pred=FioraSpectrumPredictor(state.parent,'cuda:0')\npred.model.load_state_dict(torch.load(best,map_location='cpu',weights_only=True),strict=True)"
    assert worker.count(old)==1
    worker = worker.replace(old,f"pred=FioraSpectrumPredictor({params!r},best,'cuda:0')")
    assert 'fiora_OS_v1.0.0_state.pt' not in worker
    compile(adapter,'adapter','exec')
    compile(worker,'worker','exec')
    vt = vt.replace(worker_line,"Path('/kaggle/working/_fiora_neg_worker.py').write_text("+repr(worker)+")")
    vt_line = next(l for l in vt.splitlines() if l.startswith('_VT_FILES ='))
    files = ast.literal_eval(vt_line.split('=',1)[1].strip())
    name = '_fiora_neg_driver.py'
    driver = base64.b64decode(files[name]).decode()
    lo = driver.index("    path=next(")
    hi = driver.index('\n',lo)
    driver = driver[:lo]+"    path=Path(os.environ['FIORA_FT_CHECKPOINT'])"+driver[hi:]
    driver = driver.replace("(job.stderr.splitlines() or ['FIORA worker failed'])[-1]",
                            "(job.stderr or job.stdout or 'FIORA worker failed')[-3000:]")
    compile(driver,'driver','exec')
    files[name] = base64.b64encode(driver.encode()).decode()
    sources[vt_i] = vt.replace(vt_line,'_VT_FILES = '+repr(files))
    preflight = frozen_line.lstrip()+'\nFIORA_MANIFEST_SHA='+repr(manifest_sha)+'\n'
    preflight += (root/'scripts/m45_m1_preflight.py').read_text()
    for i,(cell,source) in enumerate(zip(notebook['cells'],sources)):
        if cell['cell_type']=='code':
            compile(source,f'cell {i}','exec')
            cell['source']=source.splitlines(keepends=True)
    compile(preflight,'cell 0 preflight','exec')
    notebook['cells'].insert(0,dict(cell_type='code',metadata={},execution_count=None,
                                    outputs=[],source=preflight.splitlines(keepends=True)))
    metadata = folder/'kernel-metadata.json'
    config = json.loads(metadata.read_text())
    config['kernel_sources'].append('krishnaanchal/casmi26-fiora-runtime-bundle')
    assert not any(any(x in mount.lower() for x in ('ahmedberatozer','saner'))
                   for mount in config['dataset_sources']+config['kernel_sources'])
    out = json.dumps(notebook,separators=(',',':'))
    assert len(out.encode())<1_000_000
    stage = root/'sub_m1_v5_fiora_runtime'
    stage.mkdir(exist_ok=True)
    (stage/path.name).write_text(out)
    (stage/metadata.name).write_text(json.dumps(config,indent=2))
    print('M45 local syntax, frozen hash, and attachment checks PASS',len(out.encode()))


if __name__=='__main__':
    build(sys.argv[1])
