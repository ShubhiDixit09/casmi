
# E005 replay compatibility inventory. Labels remain unread.
from pathlib import Path
import json
import pyarrow.parquet as pq
root=next(Path('/kaggle/input').rglob('catalogue_replay_checkpoint'))
report={'root':str(root),'files':[],'documents':[]}
for p in sorted(root.rglob('*')):
 if not p.is_file():continue
 item={'path':str(p.relative_to(root)),'bytes':p.stat().st_size}
 if p.suffix=='.parquet':
  f=pq.ParquetFile(p);item.update(rows=f.metadata.num_rows,columns=f.schema_arrow.names)
 report['files'].append(item)
 if p.suffix in ('.json','.md') and p.stat().st_size<50000:
  report['documents'].append({'path':item['path'],'text':p.read_text()})
Path('/kaggle/working/e005_replay_inventory.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
