
# E005 V2 metadata eligibility and provenance audit.
import json,time
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
root=Path('/kaggle/input'); start=time.time()
train=next(p for p in root.rglob('train.parquet') if 'mass-spectra' in str(p).lower())
meta=next(p for p in root.rglob('ext_meta.parquet') if 'gnps' in str(p).lower())
known=set(pq.read_table(train,columns=['inchikey14']).column(0).to_pylist())
frame=pd.read_parquet(meta)
external=frame[~frame.inchikey14.isin(known)]
counts=external.groupby('inchikey14').size()
report=dict(rows=len(external),structures=int(len(counts)),multi_scan_structures=int((counts>=2).sum()),
 energy_fields=[c for c in frame if 'energy' in c.lower() or c.lower() in ('ce','nce')],
 adducts=external.adduct.value_counts().to_dict(),
 key_examples=external.inchikey14.head(5).tolist(),keys_length=external.inchikey14.str.len().value_counts().to_dict())
schemas=[]
for p in root.rglob('*.parquet'):
 if any(x in str(p).lower() for x in ('panel','fold','massbank','spectra.parquet')):
  try:
   f=pq.ParquetFile(p)
   schemas.append(dict(path=str(p),rows=f.metadata.num_rows,columns=f.schema_arrow.names))
  except Exception as exc: schemas.append(dict(path=str(p),error=str(exc)))
report['alternative_schemas']=schemas
report['seconds']=round(time.time()-start,1)
Path('/kaggle/working/e005_eligibility.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
