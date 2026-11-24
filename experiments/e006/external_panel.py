"""Audit external validation identities against every attached reference source."""
import json
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

root=Path('/kaggle/input')
find=lambda n: next(root.rglob(n))
external=pd.read_parquet(find('external_delta.parquet'))
known=set(pq.read_table(next(p for p in root.rglob('train.parquet') if 'competitions' in str(p)),columns=['inchikey14']).column(0).to_pylist())
gnps=set(pq.read_table(find('ext_meta.parquet'),columns=['inchikey14']).column(0).to_pylist())
mb=pd.read_parquet(find('spectra.parquet'),columns=['inchikey'])
mbkeys=set(mb.inchikey.dropna().astype(str).str[:14])
flagged=set(external.loc[external.in_train_structure.astype(bool),'scorer_key'])
rows=external[~external.scorer_key.isin(known|flagged)].copy()
report={'external_rows':len(external),'outside_competition_rows':len(rows),'outside_competition_keys':int(rows.scorer_key.nunique())}
rows=rows[~rows.scorer_key.isin(gnps|mbkeys)]
report['outside_attached_libraries_keys']=int(rows.scorer_key.nunique())
report['outside_attached_libraries_rows']=len(rows)
report['sources']=rows.source.value_counts().to_dict()
report['adducts']=rows.adduct.value_counts().to_dict()
rows.to_parquet('/kaggle/working/e006_external_queries.parquet',index=False)
Path('/kaggle/working/e006_external_panel_audit.json').write_text(json.dumps(report,indent=2))
print('E006_EXTERNAL_PANEL',json.dumps(report,indent=2))
