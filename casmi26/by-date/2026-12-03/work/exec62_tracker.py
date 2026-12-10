from pathlib import Path
import json
r=Path('casmi26_gold')
d=r/'sub_n1_0512_clean_stack'
n=json.loads((d/'notebook.ipynb').read_text())
for i,c in enumerate(n['cells']):
    if c['cell_type']=='code': compile(''.join(c['source']),f'cell{i}','exec')
m=json.loads((d/'kernel-metadata.json').read_text())
q=json.loads(Path('work/pull-exec62_n1_preflight-v2/kernel-metadata.json').read_text())
for k in ['competition_sources','dataset_sources','kernel_sources']:
    if sorted(m[k])!=sorted(q[k]): raise ValueError(k)
print('N1 syntax and remote mount parity PASS',n['metadata']['kernelspec'])
p=r/'CASMI26_MASTER_TRACKER.md'
s=p.read_text(encoding='utf8')
rows=[
'| EXEC 62 no-rank proxy | — | Fork 3 reduced proxy without base_rank or inv_base_rank | 0.642047 / 0.625787 / 0.680747 | [0.187915, 0.261939] / [0.214574, 0.305315] / [0.077867, 0.213225] | 0.542084 / 0.542421 / 0.541250 | — | COMPLETE; live parity and H1N1 head-to-head pending |',
'| EXEC 62 Sub N1 | — | Clean NLC/formula, pinned H1N1, negative FIORA and Rank-1-locked SDR | CV PENDING | — | — | — | CPU preflight v2 PASS in 8.11 s; live smoke pending |'
]
s=s.replace('\n\n### How we make promotion decisions','\n'+'\n'.join(rows)+'\n\n### How we make promotion decisions',1)
s=s.rstrip()+"""

### EXEC 62

- Account lock passed. Analog v3 was RUNNING at the non-blocking harvest; gate and SHA256s pending. 59290111 PENDING, no public score.
- Stage-2 no-rank proxy finished; its paired gains over Fork 3 baseline were positive on all three denominators. Not a rebuilt live producer. No head-to-head H1N1 CI or deployable export verified.
- Sub N1 staged locally with private FIORA runtime dataset and pinned Fold0/SimNP v3 SDR. CPU preflight v2 SUBN1_PREFLIGHT_PASS at 8.11 s; remote mounts 1 competition / 16 datasets / 3 kernels matched. This is a mount/hash/import check; SDR and full-stack hidden rerun remain unexecuted. Analog excluded pending gate. Zero GPU or submission pushes.
"""
p.write_text(s,encoding='utf8')
