import ast
from pathlib import Path
p=Path('casmi26_gold/m57_facs_vs_sdr_cpu_cv/benchmark.py')
tree=ast.parse(p.read_text(encoding='utf-8-sig'))
tree.body.pop()
ns={}
exec(compile(tree,str(p),'exec'),ns)
old=['hit','a','b','c','d']
scores={'a':(0,0),'b':(1,1),'c':(100,100),'d':(2,2)}
for arm in ['FACS_NEURAL','SDR','FACS_ANALOG']:
    qs=ns['order_tail'](old,scores,arm,0.1,0.1,set(),{})
    if qs[0]!='hit' or set(qs)!=set(old) or max(abs(i-old.index(k)) for i,k in enumerate(qs))>3:
        raise ValueError(arm)
if ns['order_tail'](old,scores,'FACS_NEURAL',.80,.1,set(),{})!=old:
    raise ValueError('Direct shield mismatch')
print('M57_TAIL synthetic invariants PASS')
