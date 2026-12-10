"""Isolate historical VT replays from a shared pre-VT artifact snapshot."""
from pathlib import Path
import csv
import shutil


def run_branches(workdir, cache, artifacts, stock_vt, fiora_vt):
    """Restore the upstream inputs and collect each branch's aligned output."""
    work, cache = Path(workdir), Path(cache)
    names = tuple(dict.fromkeys(('submission.csv', *artifacts)))
    if any(Path(name).name != name for name in names):
        raise ValueError('Pre-VT artifact names must be plain basenames')
    pre = cache/'pre_vt'
    pre.mkdir(parents=True, exist_ok=False)
    for name in names:
        source = work/name
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source,pre/name)

    def read_ids(path):
        with path.open(newline='',encoding='utf8') as stream:
            return [row['molecule_id'] for row in csv.DictReader(stream)]

    expected = read_ids(pre/'submission.csv')
    if len(expected)!=250 or len(set(expected))!=250:
        raise ValueError('Pre-VT CSV must have 250 unique query IDs')
    outputs = {}
    try:
        for key, invoke in [('k0',stock_vt),('k2',fiora_vt)]:
            for name in names:
                shutil.copy2(pre/name,work/name)
            invoke(work)
            path = work/'submission.csv'
            if read_ids(path)!=expected:
                raise ValueError(f'{key} changed query membership or ordering')
            outputs[key]=cache/f'{key}_submission.csv'
            shutil.copy2(path,outputs[key])
    finally:
        for name in names:
            shutil.copy2(pre/name,work/name)
    return outputs
