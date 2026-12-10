"""Resume the CPU evaluation using the artifacts from the first Bayesian run."""

import ast
import base64
import json
from pathlib import Path


root = Path(__file__).resolve().parents[1]
destination = root / "m08_bayes"
notebook_path = destination / "notebook.ipynb"
notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
source = notebook["cells"][0]["source"]
original = root / "m07_outputs/bayes/bayes_fp_10226.npz"
encoded = base64.b64encode(original.read_bytes()).decode("ascii")
start = source.index("cal_groups = []")
stop = source.index("vt=next(", start)
source = source[:start] + f"""
import base64, io
payload = base64.b64decode({encoded!r})
(WORK/'bayes_fp_10226.npz').write_bytes(payload)
with np.load(io.BytesIO(payload),allow_pickle=False) as saved:
    assert np.array_equal(saved['fp_bits'],bits)
    cal = (float(saved['temperature_inverse']),saved['bias'],saved['sensitivity'],saved['specificity'])
    tree = (int(saved['root']),saved['parent'],saved['child'],saved['covariance'],saved['marginal'])
    mean = {{'[M+H]+':saved['blind_pos'],'[M-H]-':saved['blind_neg']}}
pool_keys = pool.key.to_numpy()
mass = pool.mass.to_numpy()
print('Reused exactly the v1 calibration and full 10,225-edge tree',flush=True)

""" + source[stop:]
source = source.replace("'in',cal_keys+eval_keys", "'in',eval_keys")
source = source.replace(
    "for (raw,a),z in predictions(sorted(k for k in groups if k[0] in set(eval_keys))):",
    """evaluation = sorted(k for k in groups if k[0] in set(eval_keys))
print(f'Evaluating {len(evaluation)} available identity/adduct groups',flush=True)
for done,((raw,a),z) in enumerate(predictions(evaluation),1):
    if done%100==0:
        print(f'Evaluation {done}/{len(evaluation)} after {time.monotonic()-start_fit:.1f}s',flush=True)""")
ast.parse(source)
notebook["cells"][0]["source"] = source
packed = json.dumps(notebook)
assert len(packed.encode("utf-8")) < 1_000_000
notebook_path.write_text(packed, encoding="utf-8")
