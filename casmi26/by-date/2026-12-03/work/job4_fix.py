import json
from pathlib import Path
p=Path('casmi26_gold/teammate_job4_as355/notebook.ipynb')
n=json.loads(p.read_text(encoding='utf8'))
for i,cell in enumerate(n['cells']):
 if cell['cell_type']!='code':continue
 s=''.join(cell['source'])
 if i==0:
  s=s.replace("path=one('m47_candidates.parquet'","candidates_path=one('m47_candidates.parquet'").replace("json.loads(path.with_name('m47_manifest.json')","json.loads(candidates_path.with_name('m47_manifest.json')").replace('for path,sha in','for asset_path,sha in').replace("with path.open('rb')", "with asset_path.open('rb')").replace('SHA mismatch {path}','SHA mismatch {asset_path}').replace("path.stat().st_size<1000000","pq.ParquetFile(candidates_path).metadata.num_rows!=15008")
 s=s.replace('pd.read_parquet(path)','pd.read_parquet(candidates_path)')
 compile(s,f'cell {i+1}','exec')
 cell['source']=s.splitlines(keepends=True)
p.write_text(json.dumps(n,ensure_ascii=False)+'\n',encoding='utf8')
print('JOB4_SYNTAX_PASS')
