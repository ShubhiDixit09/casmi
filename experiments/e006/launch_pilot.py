"""Create a labeled external pilot and launch the archived full writer."""
import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd

root=Path('/kaggle/input')
query=pd.read_parquet('/kaggle/working/e006_external_queries.parquet')
allowed={'[M+H]+','[M-H]-','[M+Na]+','[M+NH4]+','[M+Cl]-'}
query=query[query.adduct.isin(allowed)].copy()
query=query[query.ms2_mzs.map(len)>=5]
keys=sorted(query.scorer_key.unique())[:8]
query=query[query.scorer_key.isin(keys)].copy()
assert len(keys)>=4, 'Too few valid external query identities'
query['molecule_id']='e006_'+query.scorer_key
query['spectrum_id']=['e006_external_'+str(i) for i in range(len(query))]
query['collision_energy_orig_units']='eV'
query['base_peak_intensity']=10000.
cols=['molecule_id','spectrum_id','ms2_mzs','ms2_normalized_intensities','adduct',
      'ionization_mode','instrument_type','precursor_mz','collision_energy_ev',
      'collision_energy_orig','collision_energy_orig_units','base_peak_intensity']
comp=Path('/kaggle/working/e006_comp');comp.mkdir(exist_ok=True)
query[cols].to_parquet(comp/'test.parquet',index=False)
train=next(p for p in root.rglob('train.parquet') if 'competitions' in str(p))
if not (comp/'train.parquet').exists():
    (comp/'train.parquet').symlink_to(train)
labels=query[['molecule_id','scorer_key','smiles','source','source_collection']].drop_duplicates('molecule_id')
labels.to_parquet(comp/'labels.parquet',index=False)
pd.DataFrame({'molecule_id':labels.molecule_id,'smiles':['CCO']*len(labels)}).to_csv(comp/'sample_submission.csv',index=False)
impl=Path('/kaggle/working/e006_impl')
log=open('/kaggle/working/e006_full_replay.log','w')
env=dict(os.environ,CASMI_TEST_PATH=str(comp/'test.parquet'),CASMI_SAMPLE_PATH=str(comp/'sample_submission.csv'))
proc=subprocess.Popen([sys.executable,str(impl/'replay.py'),'--notebook',str(impl/'baseline_good_boy_v3.ipynb'),
                       '--competition',str(comp),'--output','/kaggle/working'],stdout=log,stderr=subprocess.STDOUT,env=env)
receipt=dict(pid=proc.pid,queries=len(labels),spectra=len(query),status='launched',
             source_version=373056331,reference_key_overlap=0,
             caveat='Metadata-key exclusion only. Official identity and per-checkpoint roster audit remain required.')
Path('/kaggle/working/e006_pilot_launch.json').write_text(json.dumps(receipt,indent=2))
print('E006_PILOT_LAUNCH',json.dumps(receipt))
