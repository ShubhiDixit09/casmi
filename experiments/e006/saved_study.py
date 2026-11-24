"""Synchronous Kaggle commit entry point; never submit its synthetic-query CSV."""
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
WORK = Path('/kaggle/working')
sys.path.insert(0, str(HERE))

def main():
    status = {'status': 'running', 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
              'source_version': 373056331, 'purpose': 'external validation only; NOT a competition submission'}
    path = WORK / 'e006_saved_study_status.json'
    def save():
        path.write_text(json.dumps(status, indent=2))
    save()
    try:
        runpy.run_path(str(HERE / 'external_panel.py'), run_name='__main__')
        # Reuse the audited pilot input construction, but execute replay synchronously.
        source = (HERE / 'launch_pilot.py').read_text()
        source = source[:source.index("impl=Path(")]
        source = source.replace('[:8]', '[:32]')
        exec(compile(source, 'prepare_external_panel', 'exec'), {'__name__': '__main__'})
        comp = WORK / 'e006_comp'
        env = dict(os.environ, CASMI_TEST_PATH=str(comp/'test.parquet'),
                   CASMI_SAMPLE_PATH=str(comp/'sample_submission.csv'), PYTHONUNBUFFERED='1')
        subprocess.run([sys.executable, '-u', str(HERE/'replay.py'), '--notebook',
                        str(HERE/'baseline_good_boy_v3.ipynb'), '--competition', str(comp),
                        '--output', str(WORK)], env=env, check=True)
        # The archived pipeline installs the official chemistry wheel in its subprocess.
        from pilot_report import report
        from build_cache import build
        from evaluate import run
        status['report'] = report(WORK)
        status['variants'] = {}
        for variant in ('base', 'site', 'shuffle'):
            folder = WORK/'e006_caches'/variant
            build(WORK, Path('/kaggle/input'), folder, variant)
            manifest = json.loads((folder/'manifest.json').read_text())
            manifest['allow_exploratory_fit'] = True
            (folder/'manifest.json').write_text(json.dumps(manifest, indent=2))
            result = run(folder/'cache.jsonl', manifest, folder/'evaluation')
            (folder/'evaluation/evaluation.json').write_text(json.dumps(result, indent=2))
            status['variants'][variant] = result
            save()
        status['status'] = 'complete'
    except Exception as error:
        status.update(status='failed', error=repr(error))
        raise
    finally:
        train_link = WORK/'e006_comp/train.parquet'
        if train_link.is_symlink():
            train_link.unlink()
        status['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        save()
        print('E006_SAVED_STUDY', json.dumps(status), flush=True)

if __name__ == '__main__':
    main()
