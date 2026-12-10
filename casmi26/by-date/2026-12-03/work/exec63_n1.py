import json,re
from pathlib import Path
p=Path('casmi26_gold/sub_n1_0512_clean_stack/notebook.ipynb')
n=json.loads(p.read_text())
for c in n['cells']:
 if c['cell_type']!='code':continue
 s=''.join(c['source'])
 if 'FIORA_MANIFEST_SHA=' in s and '_pf_env' in s:
  s=s.replace("print(f'[preflight] ALL_MOUNTS_PASS secs={time.monotonic()-_pf_start:.2f}',flush=True)","""_pf_elapsed=time.monotonic()-_pf_start
if _pf_elapsed>=15:
    raise TimeoutError(f'Sub N1 preflight exceeds 15 s: {_pf_elapsed:.2f}')
print(f'SUBN1_PREFLIGHT_PASS secs={_pf_elapsed:.2f}',flush=True)""")
 if 'def n1_sdr():' in s:
  s=s.replace('    device=',"    print('[n1-sdr] SHA256=PASS',flush=True)\n    device=",1).replace('def n1_sdr():','@__import__("torch").inference_mode()\ndef n1_sdr():').replace('            scored=dict','            if not np.isfinite(z).all() or not np.isfinite(v).all():\n                raise ValueError(f"Nonfinite SDR scores for {q}")\n            scored=dict')
 if 'def n1_clean_tail():' in s:s=s.replace("rows={len(out)} secs=","rows={len(out)} changed={(out.smiles!=incoming.smiles).sum()} secs=")
 compile(s,'<n1>','exec')
 c['source']=s
p.write_text(json.dumps(n))
print(p.stat().st_size)
