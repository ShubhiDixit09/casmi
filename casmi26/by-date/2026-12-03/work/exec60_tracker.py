import json,re
from pathlib import Path
p=Path('casmi26_gold/CASMI26_MASTER_TRACKER.md')
data=json.loads(Path('work/exec60-results.json').read_text(encoding='utf-8-sig'))
s=p.read_text(encoding='utf8')
if '\n### EXEC 60\n' in s:
    s=s.split('\n### EXEC 60\n',1)[0].rstrip()
s=re.sub(r'(?m)^\| EXEC 60 [^\n]*\n','',s)
i=s.index('\n\n### How we make promotion decisions')
rows=['| EXEC 60 H1N1 best | — | Fork 3 dual-polarity w=1.00 unlocked, eligible-only | 0.553437 (321) / 0.520627 (231) | [0.105123, 0.162048] / [0.117641, 0.188356] | Blind MRR 0.235543 / 0.197544; paired n unreported by legacy sweep | — | Eligible-only evidence. Fixed 338 / 238 CV pending. |']
for item in data:
    groups={}
    for l in item['lines']:
        if not re.match(r'M(?:47_STAGE2|57_FORM_CLEAN|57_TAIL)\|cohort=',l): continue
        d=dict(x.split('=',1) for x in l.split('|')[1:] if '=' in x)
        if 'mrr25' in d: groups.setdefault(d['arm'],[]).append(d)
    for arm,arms in groups.items():
        results=' / '.join(f"{d['base_mrr25']} → {d['mrr25']} ({d['n']}), R/D {d['rescues']}/{d['damages']}" for d in arms)
        cis=' / '.join(f"[{d['boot95_lo']}, {d['boot95_hi']}]" for d in arms)
        blind=' / '.join(f"{d['delta_spec']} ({d['blind_n']})" for d in arms)
        rows.append(f"| EXEC 60 {arm} | — | Fork 3 fixed candidate proxy | {results} | {cis} | {blind} | — | {item['status']} |")
rows.append('| EXEC 60 FACS | — | Missing independent library similarity and protected forward pairs | CV PENDING | — | — | — | Exact FACS withheld |')
rows.append(f"| EXEC 60 Analog 15f v3 | — | Fork 3 baseline, 750-key-excluded analog index requested | CV PENDING | — | — | — | {data[-1]['status']} |")
s=s[:i]+'\n'+'\n'.join(rows)+s[i:]
s=s.rstrip()+'''

### EXEC 60

- ACCOUNT_LOCK_PASS user=krishnaanchal. EXEC 59B retired. No accessible running session was identified for cancellation. Zero GPU launches.
- Fork 3 fixed denominator 338 / 238. GOQYKNQRPGWPLP and OILAIQUEIWYQPH have no candidates, both outside NP_VT15, both RR zero. 285 paired blind queries in the export. Scope Fold0 exclusion to evaluated identities; keep the full 750-key exclusion for SimNP v3, parent spectra, blind donors and analog fitting.
- Submission 59290111 PENDING, no public score at the single CLI check.
- CPU remounts verified on Formula v5, Job 3B v2, SDR v1 and Analog v3. Original H1N1 sweep used eligibility denominators 321 / 231 and is not a fixed-cohort comparison.
'''
for item in data:
    s+=f"- {item['slug']} {item['status']}.\n"
p.write_text(s,encoding='utf8')
