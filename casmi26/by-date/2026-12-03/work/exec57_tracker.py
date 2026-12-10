from pathlib import Path
p=Path('casmi26_gold/CASMI26_MASTER_TRACKER.md')
s=p.read_text(encoding='utf-8-sig')
s=s.replace('Kaggle v3 ERROR after preflight PASS 11.12 s and zero canonical donor overlap. Hit 240 s guard before scoring all 338.','Kaggle v4 RUNNING, 1800 s guard, remote mounts verified 1 competition / 5 datasets / 0 kernels.')
s=s.replace('PENDING at EXEC 55, public score blank','PENDING at EXEC 57, public score blank')
h='### How we make promotion decisions'
s=s.replace(h,'| FACS vs SDR | — | Rank-1-locked tail comparison on exact Fold0 + SimNP v3 scored lists | CV PENDING, per-candidate 338/238 export missing | Unmeasured | Unmeasured | — | Staged locally, launch held |\n\n'+h,1)
s=s.replace(' |\n\n| FACS vs SDR',' |\n| FACS vs SDR',1)
s=s.rstrip()+"""

### EXEC 57

- ACCOUNT_LOCK_PASS user=krishnaanchal. Clean formula v4 pushed CPU-only and offline. Remote pull verified 1 competition, 5 datasets and 0 kernel sources. Formula guard 1800 s. Documentation-bearing arm skipped because separately clean field provenance was not verified. Stock GLACIER, SimNP v3 and K0 Cell 34 untouched.
- Analog 15f v2 RUNNING at check. FACS vs SDR evaluator staged under m57_facs_vs_sdr_cpu_cv. The available Job 3A Parquet is smoke-only and SimNP v3 exports per-molecule reciprocal ranks. Full paired 338/238 candidate scores and provenance are needed before pushing the benchmark.
- Submission 59290111 PENDING, no public score. Zero GPU launches.
"""
p.write_text(s,encoding='utf8')
