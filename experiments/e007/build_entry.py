"""Build deterministic, self-contained Kaggle script from tracked source."""
import base64
import gzip
import hashlib
import json
from pathlib import Path

here=Path(__file__).resolve().parent
baseline=here.parent/'e006'
files={n:(baseline/n).read_text() for n in ['baseline_good_boy_v3.ipynb','source_manifest.json','capture.py','replay.py']}
files.update({n:(here/n).read_text() for n in ['tail_fusion.py','apply_tail.py','run_inference.py']})
raw=json.dumps(files).encode()
encoded=base64.b64encode(gzip.compress(raw,mtime=0)).decode()
source='''# E007: final leader and candidate set preserved, 50/50 tail rank fusion.
# Full archived good boy V3 baseline; upstream source credits are preserved.
import base64,gzip,hashlib,json,pathlib,runpy
BUNDLE = (
'''+''.join(repr(encoded[i:i+800])+'\n' for i in range(0,len(encoded),800))+')\n'+f'EXPECTED = {hashlib.sha256(raw).hexdigest()!r}\n'+'''raw=gzip.decompress(base64.b64decode(BUNDLE))
assert hashlib.sha256(raw).hexdigest()==EXPECTED
impl=pathlib.Path('/kaggle/working/e007_impl');impl.mkdir(exist_ok=True)
for name,source in json.loads(raw).items():
    (impl/name).write_text(source)
runpy.run_path(str(impl/'run_inference.py'),run_name='__main__')
'''
compile(source,'e007_entry','exec')
(here/'kaggle_inference_entry.py').write_text(source)
print(json.dumps(dict(characters=len(source),sha256=hashlib.sha256(source.encode()).hexdigest()),indent=2))
