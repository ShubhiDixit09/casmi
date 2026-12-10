import csv
from collections import defaultdict
from pathlib import Path
import pyarrow.parquet as pq
def read(path):
 with path.open(newline='',encoding='utf-8-sig') as f:
    rows=[(r['molecule_id'],r['smiles'].split(';') if r['smiles'] else []) for r in csv.DictReader(f)]
    if len(rows)!=400 or len(dict(rows))!=400: raise ValueError(f'Bad 400-row contract: {path}')
    return rows
root=Path('casmi26_gold')
base=read(root/'sub_k0_base0512/result/submission.csv')
new=read(root/'sub_n1_0512_clean_stack_out/submission.csv')
if [k for k,_ in base]!=[k for k,_ in new]: raise ValueError('Row order changed')
m=pq.read_table('work/exec25-test/test.parquet',columns=['molecule_id','adduct']).to_pylist()
ad=defaultdict(set)
for r in m:ad[str(r['molecule_id'])].add(r['adduct'])
def report(name,selected):
    total=0; counts=[0,0,0]
    for (q,a),(_,b) in zip(base,new):
        if not selected(q):continue
        total+=1
        for i,v in enumerate((a[:1]!=b[:1],a[:25]!=b[:25],set(a[:25])!=set(b[:25]))):counts[i]+=v
    print(f'{name}: n={total} top1={counts[0]} ordered25={counts[1]} membership25={counts[2]}')
report('ALL',lambda q:True)
for label in ('[M+H]+','[M-H]-'):
    report(label,lambda q:label in ad[q])
report('dual',lambda q:{'[M+H]+','[M-H]-'}<=ad[q])
