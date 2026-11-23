"""Wait for one specific replay process, then compute final pilot diagnostics."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from pilot_report import report
from build_cache import build
from evaluate import run

work=Path('/kaggle/working')
pid=int(json.loads((work/'e006_pilot_launch.json').read_text())['pid'])
started=None
proc=Path(f'/proc/{pid}/stat')
if proc.exists():
    started=proc.read_text().split()[21]
while not (work/'e006_replay_receipt.json').exists():
    if not proc.exists() or proc.read_text().split()[2]=='Z' or (started is not None and proc.read_text().split()[21]!=started):
        failure=dict(status='replay_failed',log_tail=(work/'e006_full_replay.log').read_text()[-8000:])
        (work/'e006_finalize_status.json').write_text(json.dumps(failure,indent=2))
        print(json.dumps(failure),flush=True)
        sys.exit(1)
    time.sleep(15)
print('E006_PILOT_RESULT',json.dumps(report(work)),flush=True)
results={}
for variant in ('base','site','shuffle'):
    folder=work/'e006_caches'/variant
    try:
        cache=build(work,Path('/kaggle/input'),folder,variant)
        manifest=json.loads((folder/'manifest.json').read_text())
        result=run(folder/'cache.jsonl',manifest,folder/'evaluation')
        (folder/'evaluation/evaluation.json').write_text(json.dumps(result,indent=2))
        results[variant]=dict(cache=cache,evaluation=result)
    except Exception as error:
        results[variant]=dict(status='failed',exception=repr(error))
        print('E006_CACHE_ERROR',variant,repr(error),flush=True)
(work/'e006_finalize_status.json').write_text(json.dumps(dict(status='complete',variants=results),indent=2))
print('E006_FINALIZE',json.dumps(results),flush=True)
