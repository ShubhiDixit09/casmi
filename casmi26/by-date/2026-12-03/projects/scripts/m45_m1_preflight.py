import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

_pf_start = time.monotonic()


def _pf_digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def _pf_mount(owner, slug, kind):
    root = Path('/kaggle/input')
    for path in (root/kind/owner/slug,root/slug,root/owner/slug):
        if path.is_dir():
            return path
    raise FileNotFoundError(f'Missing required Kaggle mount: {owner}/{slug}')


def _pf_file(mount, name):
    paths = sorted(mount.rglob(name))
    if len(paths)!=1:
        raise FileNotFoundError(f'Expected one {name} under {mount}, got {paths}')
    return paths[0]


_pf_runtime = _pf_mount('krishnaanchal','casmi26-fiora-runtime-bundle','notebooks')/'fiora_runtime'
_pf_manifest = _pf_runtime/'manifest.json'
assert _pf_digest(_pf_manifest)==FIORA_MANIFEST_SHA, 'FIORA runtime manifest SHA256 mismatch'
_pf_doc = json.loads(_pf_manifest.read_text())
assert _pf_doc['offline_import']=='PASS'
for _pf_rel,_pf_meta in _pf_doc['files'].items():
    _pf_path = _pf_runtime/_pf_rel
    assert _pf_path.suffix not in {'.pt','.pth','.ckpt'}
    assert _pf_path.stat().st_size==_pf_meta['bytes'] and _pf_digest(_pf_path)==_pf_meta['sha256'],_pf_rel

_pf_best = _pf_file(_pf_mount('krishnaanchal','casmi26-fiora-timstof-ft','notebooks'),'fiora_timstof_best.pt')
assert _pf_digest(_pf_best)=='f055f4876db8b595196a60b0608a4d0829c09249b360003e034200b53dd91ad8'
_pf_assets = _pf_mount('dmitriigluzdov','casmi26-attributed-v4g-reproduction-assets','datasets')
_pf_gl = _pf_file(_pf_assets,'gl_runner.py').parent
assert _pf_digest(_pf_gl/'ckpt/glacier.pt')=='9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12'
assert _pf_file(_pf_assets,'ice_runner.py').is_file()
assert _pf_file(_pf_mount('ishankarnick','casmi26-vtpid','datasets'),'vt_pid.npy').is_file()
assert hashlib.sha256(FROZEN_B64.encode()).hexdigest()=='2a0cb5f621e46dd060d3035f8468166cdb4212d104abbf83d0dc7610511e83c3'
_pf_env = dict(os.environ,PYTHONPATH=str(_pf_runtime/'source'),PYTHONDONTWRITEBYTECODE='1')
subprocess.run([sys.executable,'-S','-c','import fiora; assert fiora.__file__'],
               env=_pf_env,check=True,timeout=3)
os.environ.update(FIORA_RUNTIME_DIR=str(_pf_runtime),FIORA_RUNTIME_MANIFEST_SHA=FIORA_MANIFEST_SHA,
                  FIORA_FT_CHECKPOINT=str(_pf_best))
print(f'[preflight] ALL_MOUNTS_PASS secs={time.monotonic()-_pf_start:.2f}',flush=True)
