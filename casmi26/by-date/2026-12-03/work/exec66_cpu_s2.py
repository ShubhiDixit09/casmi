from pathlib import Path
import json
r=Path('casmi26_gold')
d=r/'exec66_s2_cpu';d.mkdir(exist_ok=True)
n=json.loads((r/'exec65_s2_collector_check/notebook.ipynb').read_text())
s=n['cells'][1]['source']
lib=(r/'sub_s2_0512_stage2_reranker/stage2_raw_collector.py').read_text()
i=s.index('import time\nimport lightgbm')
j=s.index('import numpy as np')
s=s[:j]+lib+'\n'+s[i:]
mark='    h=collect(g,qid,g.smiles.tolist(),top25=False)'
s=s.replace(mark,'''\n    keys=['query_id','smiles']
    cols={'neural':['base_neural','v3'],'ice':['ice_cos','ice_match'],
          'glacier':['glacier_cos','glacier_match'],'fiora':['fiora_cos','fiora_match'],
          'parent':['vt_pid_cos','vt_pid_matches']}
    fixtures={k:g[keys+v].copy() for k,v in cols.items()}
    channels={c for cs in cols.values() for c in cs}
    actual=assemble_live_raw(g.drop(columns=list(channels)),fixtures)
    h=collect(actual,qid,g.smiles.tolist(),top25=False)''')
s=s.replace('collect(g,qid,top)','collect(actual,qid,top)').replace('SUBS2_COLLECTOR_FIXTURE_PASS','SUBS2_ASSEMBLY_FIXTURE_PASS')
compile(s,'<s2 assembly cpu>','exec')
n['cells'][1]['source']=s
(d/'notebook.ipynb').write_text(json.dumps(n))
m=json.loads((r/'exec65_s2_collector_check/kernel-metadata.json').read_text())
m.update(id='krishnaanchal/casmi26-sub-s2-exec66-cpu-e2e',title='casmi26-sub-s2-exec66-cpu-e2e')
(d/'kernel-metadata.json').write_text(json.dumps(m))
