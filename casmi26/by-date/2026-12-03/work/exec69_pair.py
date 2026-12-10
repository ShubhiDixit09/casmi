import json
from pathlib import Path
p=Path('casmi26_gold/exec67_s2_live_cpu/notebook.ipynb')
n=json.loads(p.read_text(encoding='utf8'))
s=''.join(n['cells'][1]['source'])
a=s.index("        pool=incoming.loc[key,'smiles'].split(';')[:8]")
b=s.index('        return key,pool',a)
s=s[:a]+"""        full=incoming.loc[key,'smiles'].split(';')[:25]
        pool=full[:8]
        if len(pool)<4:
            continue
        if same_formula:
            by_formula={}
            for rank,sm in enumerate(full):
                f=formula(sm)
                if f is not None:
                    by_formula.setdefault(f,[]).append(rank)
            pair=next((idx[:2] for idx in by_formula.values() if len(idx)>=2),None)
            if pair is None:
                continue
            indices=sorted(set(pair) | set([i for i in range(len(full)) if i not in pair][:6]))
            pool=[full[i] for i in indices]
"""+s[b:]
s=s.replace('No test positive same-formula group in N1 top eight under the 0.90 gate','No eligible test positive same-formula group across N1 top 25 under the 0.90 gate')
compile(s,'<CPU>', 'exec')
n['cells'][1]['source']=s.splitlines(keepends=True)
p.write_text(json.dumps(n),encoding='utf8')
print('CPU_DIAGNOSTIC_BOUNDED_PAIR_SYNTAX_PASS')
