"""Finish the active pilot, repair query routing, then finalize its reports."""
import json
import subprocess
import sys
import time
from pathlib import Path
import psutil

work=Path('/kaggle/working')
for process in psutil.process_iter(['pid','cmdline']):
    if '/kaggle/working/e006_impl/finalize_pilot.py' in (process.info['cmdline'] or []):
        process.terminate()
        try: process.wait(timeout=10)
        except psutil.TimeoutExpired: process.kill()
pid=int(json.loads((work/'e006_pilot_launch.json').read_text())['pid'])
while not (work/'e006_replay_receipt.json').exists():
    try:
        process=psutil.Process(pid)
        if process.status()==psutil.STATUS_ZOMBIE:
            raise RuntimeError('Initial replay ended without a final receipt')
    except psutil.NoSuchProcess:
        raise RuntimeError('Initial replay ended without a final receipt')
    time.sleep(15)
for script in ('repair_suffix.py','finalize_pilot.py'):
    print('E006 CONTINUE',script,'START',flush=True)
    result=subprocess.run([sys.executable,str(work/'e006_impl'/script)],cwd=work)
    if result.returncode:
        raise RuntimeError(f'{script} failed with exit {result.returncode}')
    print('E006 CONTINUE',script,'DONE',flush=True)
