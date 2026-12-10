FIORA_MANIFEST_SHA='9fe12a1b8bcd3aad20916a607e7d6bd652dc3b49fa9a5210cb472d75ede45566'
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


_pf_runtime = _pf_mount('krishnaanchal','casmi26-fiora-runtime-mount','datasets')/'fiora_runtime'
_pf_manifest = _pf_runtime/'manifest.json'
if not (_pf_digest(_pf_manifest) == FIORA_MANIFEST_SHA): raise RuntimeError('FIORA runtime manifest SHA256 mismatch')
_pf_doc = json.loads(_pf_manifest.read_text())
if not (_pf_doc['offline_import'] == 'PASS'): raise RuntimeError('Sub N1 preflight check failed')
for _pf_rel,_pf_meta in _pf_doc['files'].items():
    _pf_path = _pf_runtime/_pf_rel
    if not (_pf_path.suffix not in {'.pt', '.pth', '.ckpt'}): raise RuntimeError('Sub N1 preflight check failed')
    if not (_pf_path.stat().st_size == _pf_meta['bytes'] and _pf_digest(_pf_path) == _pf_meta['sha256']): raise RuntimeError(_pf_rel)

_pf_best = _pf_file(_pf_mount('krishnaanchal','casmi26-fiora-timstof-ft','notebooks'),'fiora_timstof_best.pt')
if not (_pf_digest(_pf_best) == 'f055f4876db8b595196a60b0608a4d0829c09249b360003e034200b53dd91ad8'): raise RuntimeError('Sub N1 preflight check failed')
_pf_assets = _pf_mount('dmitriigluzdov','casmi26-attributed-v4g-reproduction-assets','datasets')
_pf_gl = _pf_file(_pf_assets,'gl_runner.py').parent
if not (_pf_digest(_pf_gl / 'ckpt/glacier.pt') == '9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12'): raise RuntimeError('Sub N1 preflight check failed')
if not (_pf_file(_pf_assets, 'ice_runner.py').is_file()): raise RuntimeError('Sub N1 preflight check failed')
if not (_pf_file(_pf_mount('ishankarnick', 'casmi26-vtpid', 'datasets'), 'vt_pid.npy').is_file()): raise RuntimeError('Sub N1 preflight check failed')
if hashlib.sha256(_q1_original_pin.encode()).hexdigest()!='2a0cb5f621e46dd060d3035f8468166cdb4212d104abbf83d0dc7610511e83c3':raise RuntimeError('K0 mismatch')
_pf_env = dict(os.environ,PYTHONPATH=str(_pf_runtime/'source'),PYTHONDONTWRITEBYTECODE='1')
subprocess.run([sys.executable,'-S','-c','import fiora; print(fiora.__file__)'],
               env=_pf_env,check=True,timeout=3)
os.environ.update(FIORA_RUNTIME_DIR=str(_pf_runtime),FIORA_RUNTIME_MANIFEST_SHA=FIORA_MANIFEST_SHA,
                  FIORA_FT_CHECKPOINT=str(_pf_best))
_pf_ice = _pf_file(_pf_assets,'ice_runner.py').parent
for name,prefix in [('gen.pt','deef0451'),('inten.pt','c49e330e')]:
    ckpt=_pf_ice/'ckpt'/name
    if not _pf_digest(ckpt).startswith(prefix):
        raise RuntimeError(f'ICEBERG pin mismatch {ckpt}')


_q1_physics={'ice':_pf_ice,'gl':_pf_gl}
for _kind,_pkg in _q1_physics.items():
    _names=('ckpt/gen.pt','ckpt/inten.pt','fuse.py','ice_runner.py') if _kind=='ice' else ('ckpt/glacier.pt','gl_fuse.py','gl_runner.py')
    _manifest=json.loads((_pkg/'MANIFEST.json').read_text())['files']
    for _file in _names:
        _record=_manifest[_file]
        _sha=_record['sha256'] if isinstance(_record,dict) else _record
        if _pf_digest(_pkg/_file)!=_sha:raise RuntimeError(f'{_kind} manifest mismatch: {_file}')
_q1_specs={
 'v7-crossphys':('final_crossphys.pt','v7_crossphys_kit.py','magma_v2_kit.py'),
 'v7-xinst':('v7_g_xinst_final/final_model.pt','v7_xinst_kit.py'),
 'v9-fwdfrag':('final_v9_fwdfrag.pt','v9_fwdfrag_kit.py','v6_phys_kit.py'),
 'v10-fwdfrag':('final_v10_fwdfrag.pt','best_validation_v10_fwdfrag.pt','v10_fwdfrag_kit.py'),
 'v11-isomercross':('best_validation_v11_isomercross.pt','final_v11_isomercross.pt','v11_isomer_crossphys_kit.py'),
}
_q1_mounts={}
for _bundle,_files in _q1_specs.items():
    _mount=_pf_mount('jnliang','casmi26-scorer-'+_bundle,'datasets')
    _q1_mounts[_bundle]=_mount
    for _rel in _files:
        _asset=_mount/_rel
        if not _asset.is_file() or not _asset.stat().st_size:raise FileNotFoundError(_asset)
        if _asset.suffix=='.py':compile(_asset.read_bytes(),str(_asset),'exec')
for _path in Path('/kaggle/input').rglob('*'):
    if any(x in _path.parts for x in ('ahmedberatozer','analog_ranker3.txt')):raise RuntimeError(f'Excluded input: {_path}')
print(f'SUBQ1_PREFLIGHT_PASS|bundles=5|checkpoints=7|ICEBERG=PASS|GLACIER=PASS|FIORA=PASS|secs={time.monotonic()-_pf_start:.2f}',flush=True)
