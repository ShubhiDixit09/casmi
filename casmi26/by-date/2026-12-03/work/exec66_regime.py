from pathlib import Path
import json
d=Path('casmi26_gold/sub_s2_0512_stage2_reranker')
p=d/'notebook.ipynb';n=json.loads(p.read_text())
for c in n['cells']:
 if c['cell_type']!='code' or 'def s2_live_apply():' not in ''.join(c['source']):continue
 s=''.join(c['source'])
 s='\n'.join(l for l in s.splitlines() if not l.startswith(('    evidence=pd.read_parquet','    high=set(evidence.groupby')))
 s=s.replace('        if q in high:\n            revised.append(value)\n            continue\n','')
 s=s.replace("        g=groups.get(q)\n        if g is None", """        g=groups.get(q)
        if g is not None and g.direct_lib_sim.notna().all() and g.direct_lib_sim.nunique()==1 and float(g.direct_lib_sim.iloc[0])>=.90:
            revised.append(value)
            continue
        if g is None""")
 compile(s,'<s2>','exec')
 c['source']=s
p.write_text(json.dumps(n))
with (d/'INPUTS.md').open('a',encoding='utf8') as f:
 f.write('\nEXEC 66 adds a schema-checked raw-channel join with explicit cosine/match coverage consistency, and uses the raw direct_lib_sim field for the 0.90 gate. The production path still needs complete upstream channel outputs. The CPU assembly fixture uses recorded Fork 3 channels and does not certify live generation.\n')
