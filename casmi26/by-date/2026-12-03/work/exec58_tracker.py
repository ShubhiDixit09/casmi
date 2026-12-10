from pathlib import Path
p=Path('casmi26_gold/CASMI26_MASTER_TRACKER.md')
s=p.read_text(encoding='utf8')
s=s.replace('shubhidixit06/not-not-not-m @ 377098030. Exact diff unverified.', 'shubhidixit06/not-not-not-m v2 @ 377098030. K0 frozen core, locked NLC before VT, LOTUS-informed formula consensus and H1N1; adds ahmedberatozer ICEBERG/GLACIER. FLAG.')
s=s.replace('shubhidixit06/not-not-not-motu @ 377488845. Exact diff unverified.', 'shubhidixit06/not-not-not-motu v4 @ 377488845. V66AG analog dump/replay with embedded unverified ranker, LOTUS-informed formula overlay, H1N1, no standalone NLC. K0 mount list. FLAG.')
s=s.replace('PENDING at EXEC 57, public score blank','PENDING at EXEC 58, public score blank')
s=s.replace('Clean no-LOTUS formula, EXEC 55','Clean no-LOTUS formula, EXEC 57')
pos=s.index('\n\n### How we make promotion decisions')
s=s[:pos]+'\n| Unified full-stack CV | — | Fixed 338 / 238 / Iso174 ladder, incremental and root paired comparisons | CV PENDING | Unmeasured | Unmeasured | — | CPU notebook staged, real 35-row schema fixture PASS. Needs full paired scores, stage traces and Iso174 manifest. |'+s[pos:]
s=s.rstrip()+"""

### EXEC 58

- Reharvested both CPU errors. Clean Formula v4 timed out in baseline replay at the 1800 s guard. Analog 15f v2 timed out in the same shared replay at 3000 s. No CV table or analog weights.
- Team source and exact script-version output receipts verified: 59249035 at 0.516 uses notebook v2 / 377098030; 59290111 PENDING uses notebook v4 / 377488845. The first carries unverified ahmedberatozer ICEBERG and GLACIER mounts and applies LOTUS-informed formula consensus. The second is a 36-cell normalized executable match to Kozykappa's no-standalone-NLC overlay branch, with the bundled unverified analog ranker plus LOTUS-informed formula overlay. Its named mount list matches K0. No direct rebase.
- Unified CV notebook staged under unified_cv_evaluator. Real Job 3A smoke Parquet schema and ledger emitter passed with 35 rows / 3 queries. Full scored export, upstream exact stage-order traces and Iso174 cohort receipt required. No pushes and zero GPU launches.
"""
p.write_text(s,encoding='utf8')
