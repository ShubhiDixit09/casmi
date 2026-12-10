from pathlib import Path
import json
p=Path('casmi26_gold/teammate_job4_as355/notebook.ipynb')
n=json.loads(p.read_text())
s=n['cells'][1]['source'].replace("launch_model(policy,gl,gl/'gl_runner.py'","launch_model('gl',gl,gl/'gl_runner.py'")
s=s.replace("    maps[policy],_=launch_model", "    for file in (WORK/'gl_out.json',WORK/'gl_out.json.meta.json'):\n        file.unlink(missing_ok=True)\n    maps[policy],_=launch_model")
s=s.replace("pd.DataFrame(rows).to_parquet", """if not rows:raise ValueError('No shared finite policy scores')
print(f'M66_AS355|COVERAGE|rows={len(rows)}|queries={len({r["query_id"] for r in rows})}',flush=True)
pd.DataFrame(rows).to_parquet""")
compile(s,'<job4>', 'exec')
n['cells'][1]['source']=s
p.write_text(json.dumps(n))
