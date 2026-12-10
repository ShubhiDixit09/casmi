import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def score(request, budget, *, pinned=True):
    start = time.monotonic()
    root = Path('/kaggle/input')
    expected = '9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12'
    gl = None
    digests = []
    for runner in root.rglob('gl_runner.py'):
        if 'casmi26-glacier' not in runner.parts:
            continue
        candidate = runner.parent
        manifest = json.loads((candidate/'MANIFEST.json').read_text())
        assert manifest['ckpt_source_sha256'] == '5a47cecca707d3abd5a49c7dbac99d100aa2a586d5d4f848f1e8e35140d7db11'
        with (candidate/'ckpt/glacier.pt').open('rb') as fh:
            digest = hashlib.file_digest(fh, 'sha256').hexdigest()
        digests.append(digest)
        if digest == manifest['files']['ckpt/glacier.pt']['sha256'] and (not pinned or digest == expected):
            gl = candidate
            break
    if gl is None:
        raise RuntimeError(f'GLACIER checkpoint SHA256 mismatch: mounted {digests}; required {expected}')
    ice = next(p.parent for p in root.rglob('ice_runner.py') if 'casmi26-iceberg' in p.parts)
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    with tempfile.TemporaryDirectory(dir='/kaggle/working') as tmp:
        work = Path(tmp)
        site = work/'site'
        bundled = sorted((ice/'wheels').glob('*.whl*'))
        wheels = []
        for p in bundled:
            if not p.name.startswith('rdkit'):
                dest = work/p.name.removesuffix('.ice')
                shutil.copyfile(p, dest)
                wheels.append(str(dest))
        wheels.append(str(next(p for p in root.rglob('rdkit-2025.3.6-*.whl') if tag in p.name)))
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps',
                        '--no-compile', '--target', str(site), *wheels], check=True,
                       capture_output=True, timeout=budget)
        (site/'.ice_site_ok').write_text('\n'.join(p.name for p in bundled))
        items = [dict(mid=k, cands=[s for s in d['smiles'] if s], spectra=d['spectra']) for k,d in request.items()]
        inp, out = work/'in.json', work/'out.json'
        inp.write_text(json.dumps(items, allow_nan=False))
        left = max(1, budget - (time.monotonic()-start) - 5)
        subprocess.run([sys.executable, str(gl/'gl_runner.py'), str(gl), str(inp), str(out),
                        '--device','cuda','--budget',str(int(left)),'--site',str(site),
                        '--wheels',str(ice/'wheels'),'--any-rdkit'],
                       check=True, capture_output=True, timeout=left+3)
        raw = json.loads(out.read_text())
        meta_path = Path(str(out)+'.meta.json')
        sec = json.loads(meta_path.read_text()).get('seconds') if meta_path.exists() else None
        result = {}
        for k, d in request.items():
            vals = [raw.get(k, {}).get(s) for s in d['smiles']]
            result[k] = [v if isinstance(v, (int,float)) and math.isfinite(v) else None for v in vals]
        return result, sec or time.monotonic()-start, digest


if __name__ == '__main__':
    req, out = map(Path, sys.argv[1:3])
    result, seconds, _ = score(json.loads(req.read_text()), float(sys.argv[3]))
    temp = out.with_suffix('.tmp')
    temp.write_text(json.dumps(result, allow_nan=False))
    temp.replace(out)
    out.with_suffix('.time').write_text(str(seconds))
