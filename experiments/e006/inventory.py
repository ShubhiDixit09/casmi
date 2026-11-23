"""Inventory validation resources before spending GPU time on full inference."""
import hashlib
import json
import time
from pathlib import Path
import pyarrow.parquet as pq

start = time.time()
root = Path('/kaggle/input')
report = {'source_version': 373056331, 'parquet': [], 'provenance': []}
for path in sorted(root.rglob('*.parquet')):
    schema = pq.read_schema(path)
    report['parquet'].append(dict(path=str(path), rows=pq.ParquetFile(path).metadata.num_rows,
                                  columns=schema.names))
for path in sorted(root.rglob('*')):
    if path.suffix.lower() in ('.json', '.md') and path.stat().st_size < 200000:
        if any(term in str(path).lower() for term in ['audit','split','model_inputs','readme','manifest']):
            raw = path.read_bytes()
            report['provenance'].append(dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),
                                             text=raw.decode(errors='replace')))
report['seconds'] = time.time()-start
Path('/kaggle/working/e006_resource_inventory.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k != 'provenance'},indent=2))
print('Provenance documents',len(report['provenance']))
