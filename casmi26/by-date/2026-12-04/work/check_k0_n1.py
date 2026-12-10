import csv
from pathlib import Path
r=Path('casmi26_gold')
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return {x['molecule_id']:x['smiles'].split(';') for x in csv.DictReader(f)}
k=read(r/'sub_k0_base0512/result/submission.csv')
for name in ['baseline_submission','submission']:
 n=read(r/f'sub_n1_0512_clean_stack_out/{name}.csv')
 print(name, len(k),len(n),set(k)==set(n),sum(n[x][0]!=k[x][0] for x in k),sum(n[x]!=k[x] for x in k),sum(set(n[x])!=set(k[x]) for x in k))
