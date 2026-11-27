"""Replay stages 15 onward with explicit query routing and verified P5 cache reuse."""
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import pandas as pd
from replay import adapt_outer
from capture import capture


def repair(work, notebook_path):
    work=work.resolve();os.chdir(work)
    competition=work/'e006_comp'
    notebook=json.loads(notebook_path.read_text())
    receipt=work/'e006_replay_receipt.json'
    if not receipt.exists():
        raise ValueError('Initial replay must finish before repairing its suffix')
    snapshot=work/'submission_pre_apex_extlib.csv'
    if not snapshot.exists():
        raise ValueError('Pre-overlay baseline snapshot unavailable')
    original=json.loads(receipt.read_text())
    (work/'e006_initial_replay_receipt.json').write_text(json.dumps(original,indent=2))
    shutil.copyfile(work/'submission.csv',work/'submission_before_routing_repair.csv')
    shutil.copyfile(snapshot,work/'submission.csv')
    frozen=work/'p2s_code/frozen_0465.ipynb'
    frozen_sha=hashlib.sha256(frozen.read_bytes()).hexdigest()
    scope=dict(__name__='__main__',ROOT=work,INPUT=Path('/kaggle/input'),COMP=competition,
               CODE=work/'p2s_code',PIPELINE_DONE=True,IS_RERUN=True,COMMIT_MODE='full',
               NB_T0=time.time(),FROZEN=frozen,FROZEN_SHA256=frozen_sha)
    for index in range(15,25):
        if index==17:
            continue
        source=adapt_outer(index,''.join(notebook['cells'][index]['source']),competition)
        if index==18:
            start=source.index('def _p5_rerun(')
            end=source.index('def _p5_select(',start)
            source=source[:start]+'''def _p5_rerun(deadline,root):
    cached=_p5_json.loads((_P5_Path(root)/'p5tail_e1.json').read_text())
    assert cached['frozen_sha256']==FROZEN_SHA256
    assert cached['runner_sha256']==_P5_RUNNER_SHA256
    assert cached['n_err']==0 and cached['is_rerun']
    assert set(cached['molecules_data'])==set(_p5_mids)
    return cached

'''+source[end:]
        print('E006 REPAIRED CELL',index,'START',flush=True)
        exec(compile(source,f'e006_repaired_{index}','exec'),scope)
        print('E006 REPAIRED CELL',index,'DONE',flush=True)
    expected=pd.read_parquet(competition/'test.parquet').molecule_id.unique().tolist()
    result=capture(work/'submission.csv',expected,work/'e006_capture')
    result.update(source_version=373056331,final_writer_executed=True,
                  repaired_query_routing_cells=[15,16,20,21],p5_cache_reused=True,
                  frozen_sha256=frozen_sha,training_exclusions_verified=False,
                  reference_exclusions_verified=False)
    (work/'e006_replay_receipt.json').write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    print(json.dumps(repair(Path('/kaggle/working'),Path('/kaggle/working/e006_impl/baseline_good_boy_v3.ipynb')),indent=2))
