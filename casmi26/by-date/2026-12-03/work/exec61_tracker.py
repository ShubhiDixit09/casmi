from pathlib import Path
p=Path('casmi26_gold/CASMI26_MASTER_TRACKER.md')
s=p.read_text(encoding='utf8')
rows=[]
groups={}
for l in Path('casmi26_gold/exec61_verified_metrics.txt').read_text(encoding='utf-8-sig').splitlines():
 d=dict(x.split('=',1) for x in l.split('|')[1:] if '=' in x)
 groups.setdefault(d['arm'],[]).append(d)
for a,ds in groups.items():
 scores=' / '.join(f"{d['mrr25']} ({d['n']}), R/D {d['rescues']}/{d['damages']}" for d in ds)
 ci=' / '.join(f"[{d['boot95_lo']}, {d['boot95_hi']}]" for d in ds)
 blind=' / '.join(f"{d['delta_spec']} ({d['blind_n']})" for d in ds)
 rows.append(f'| EXEC 61 {a} | — | Fork 3 grouped OOF proxy, ALL / NP / NON-NP | {scores} | {ci} | {blind} | — | COMPLETE, live parity unverified |')
s=s.replace('\n\n### How we make promotion decisions','\n'+'\n'.join(rows)+'\n\n### How we make promotion decisions',1)
s=s.rstrip()+"""

### EXEC 61

- ACCOUNT_LOCK_PASS user=krishnaanchal. Stage-2 CPU stress v1 completed with one dataset and one kernel mount verified. Full, no-NP-likeness, reduced proxy and Cat-heavy proxy rows are above. Deployable model export withheld because exact live feature parity remains unverified.
- Analog v3 RUNNING; no metrics or SHA256s available at harvest. Submission 59290111 PENDING, no public score.
- Sub N1 local draft stages clean NLC then mass/formula, pinned positive H1N1 at weight 1.00 with dual polarity and 0.90 lock, plus inherited negative FIORA from M1 runtime bundle. Frozen pin, Python 3 and syntax pass. Precise live SDR wiring and requested FIORA mount parity outstanding. Analog gate pending. No submission or GPU push.
"""
p.write_text(s,encoding='utf8')
