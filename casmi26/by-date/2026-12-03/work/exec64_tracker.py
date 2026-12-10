from pathlib import Path
p=Path('casmi26_gold/CASMI26_MASTER_TRACKER.md')
s=p.read_text(encoding='utf8')
s=s.replace('| EXEC 63 Sub N1 | — |','| EXEC 63 Sub N1 | 59303729 |')
s=s.replace('GPU smoke v1 COMPLETE; READY FOR UI SUBMIT. 1/16/3 mounts verified.','GPU smoke v1 COMPLETE; submitted 59303729, PENDING. Exact production CV still pending; chained Fork 3 proxy below.')
rows={}
for l in Path('casmi26_gold/exec64_verified_metrics.txt').read_text(encoding='utf-8-sig').splitlines():
 if not l.startswith('M64_CHAIN|'):continue
 d=dict(x.split('=',1) for x in l.split('|')[1:]); rows.setdefault(d['arm'],[]).append(d)
out=[]
for arm,ds in rows.items():
 m=' / '.join(f"{d['mrr25']} ({d['n']}), R/D {d['rescues']}/{d['damages']}" for d in ds)
 ci=' / '.join(f"[{d['prev_lo']}, {d['prev_hi']}]" for d in ds)
 b=' / '.join(f"{d['delta_spec']} ({d['blind_n']})" for d in ds)
 out.append(f"| EXEC 64 {arm} | — | Fixed Fork 3 replay; CI vs {ds[0]['prev']} | {m} | {ci} | {b} | — | COMPLETE, production stage replay unverified |")
s=s.replace('\n\n### How we make promotion decisions','\n'+'\n'.join(out)+'\n\n### How we make promotion decisions',1)
s=s.rstrip()+"""

### EXEC 64

- ACCOUNT_LOCK_PASS user=krishnaanchal. CPU chained replay COMPLETE, 0 competition / 1 dataset / 2 kernel mounts verified. S2 inference in CV used only each query's held-out fold models, not the deployment ensemble. Fixed 338/238/100 and matched blind 285/203/82. Fork 3 top-25 replay differs from exact production VT candidate generation, physics coverage and live order. S2 vs N1 CI crosses zero on non-NP.
- S2 CPU preflight COMPLETE: bundle SHA256 12/12, 10.07 s, 1 competition / 16 datasets / 4 kernels. Local consumer staged. Upstream raw-score collector incomplete; no GPU or submission push.
- Analog 15f v3 ERROR, Library.add does not exist (Library.adduct is the field). The index reported zero canonical overlap, then failed before fit or predictions.
- N1 submission 59303729 and 59290111 PENDING in the single check. Pulled and audited two public 0.521-claim sources. Kozykappa switches H1N1 input policy to AS355; Koushik adds guarded analog rank-2 insertion. Both reuse the same unverified embedded ranker and LOTUS-informed overlay. See audit_0521/AUDIT.md.
"""
p.write_text(s,encoding='utf8')
