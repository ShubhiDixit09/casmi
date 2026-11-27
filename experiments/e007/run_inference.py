"""Run the archived 0.505 writer on actual competition inputs, then frozen tail blend."""
import json
import os
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
# Rehearse all visible examples as well as all hidden examples. No dummy fast commit.
os.environ['KAGGLE_IS_COMPETITION_RERUN']='1'
work=Path('/kaggle/working')
competition=next(p.parent for p in Path('/kaggle/input/competitions').rglob('test.parquet')
                 if (p.parent/'train.parquet').is_file() and (p.parent/'sample_submission.csv').is_file())
os.environ['CASMI_TEST_PATH']=str(competition/'test.parquet')
os.environ['CASMI_SAMPLE_PATH']=str(competition/'sample_submission.csv')
from replay import run
baseline=run(HERE/'baseline_good_boy_v3.ipynb',competition,work)
from apply_tail import apply
receipt=apply(work,weight=.5)
from capture import capture
import pandas as pd
sample=pd.read_csv(competition/'sample_submission.csv',dtype=str)
final=capture(work/'submission.csv',sample.molecule_id.tolist(),work/'e007_capture')
(work/'e007_inference_status.json').write_text(json.dumps(dict(status='complete',baseline=baseline,tail=receipt,final=final),indent=2))
print('E007_INFERENCE_COMPLETE',json.dumps(final),flush=True)
