import hashlib
import json
import time
from pathlib import Path

start = time.monotonic()
mount = Path('/kaggle/input')
paths = sorted(mount.rglob('m57_oof_tail_manifest.json'))
if len(paths) != 1:
    raise FileNotFoundError('Expected one verified 338-query OOF tail manifest')
manifest = json.loads(paths[0].read_text())
payload = paths[0].with_name('m57_oof_tail_rows.json')
if not payload.is_file():
    raise FileNotFoundError(payload)
if hashlib.sha256(payload.read_bytes()).hexdigest() != manifest['rows_sha256']:
    raise ValueError('Candidate score export SHA256 mismatch')
print(f'M57_TAIL_PREFLIGHT|manifest={paths[0]}|rows={payload}|secs={time.monotonic()-start:.2f}',flush=True)
