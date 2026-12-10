import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

pkg, site, request, out, wheels = sys.argv[1:6]
checkpoint = Path(pkg)/'ckpt/glacier.pt'
with checkpoint.open('rb') as stream:
    assert hashlib.file_digest(stream,'sha256').hexdigest() == '9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12'
spec = importlib.util.spec_from_file_location('gl_runner', Path(pkg)/'gl_runner.py')
gl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gl)
log = gl.Log(True)
gl.setup_env(SimpleNamespace(pkg=pkg, site=site, wheels=wheels, any_rdkit=True),log)
import numpy as np
import torch

assert torch.cuda.device_count() == 2, f'expected 2 GPUs, got {torch.cuda.device_count()}'
torch.set_num_threads(1)
device = 'cuda:0'
model = gl.load_model(pkg,device,log)
pred = gl.Predictor(model,device,64,log)
smiles = json.loads(Path(request).read_text())
jobs = [(s,'[M+H]+','QTOF',20.) for s in smiles]
began = time.monotonic()
for job in jobs:
    gl.smiles_ok(job[0])
valid = {j for j in jobs if gl._CANON[j[0]][0] is not None}
with torch.inference_mode():
    pred.predict(valid,float(sys.argv[6]))
torch.cuda.synchronize()
elapsed = time.monotonic()-began
mz, it, idx = [], [], []
for i,j in enumerate(jobs):
    p = pred.cache.get(j)
    if p is None:
        continue
    order = np.argsort(-p[1],kind='stable')[:64]
    order = order[np.argsort(p[0][order],kind='stable')]
    m, a = np.zeros(64,np.float16), np.zeros(64,np.float16)
    m[:len(order)], a[:len(order)] = p[0][order], p[1][order]
    idx.append(i)
    mz.append(m)
    it.append(a)
np.savez_compressed(out, mz=np.asarray(mz,np.float16), intensity=np.asarray(it,np.float16),
                    idx=np.asarray(idx,np.int32), seconds=elapsed, gpus=torch.cuda.device_count())
