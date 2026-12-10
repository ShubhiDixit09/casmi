from pathlib import Path
p=Path('casmi26_gold/CASMI26_MASTER_TRACKER.md')
s=p.read_text(encoding='utf-8-sig')
head, sep, tail=s.partition('\n# CASMI26 Master Tracker')
out=[]
for line in head.splitlines():
    if line.startswith('| ') and len(line.split('|'))==10 and not line.startswith(('| Sub |','| --- |')):
        a=line.split('|')
        if a[4].strip()=='—': a[4]=' Exact-arm CV missing '
        if a[5].strip()=='—': a[5]=' Unmeasured '
        if a[6].strip()=='—': a[6]=' Unmeasured '
        line='|'.join(a)
    if line.startswith('| Formula clean no-LOTUS v4 |'):
        line=line.replace('EXEC 55 CLI push v3, all mounts verified, RUNNING','Kaggle v3 ERROR after preflight PASS 11.12 s and zero canonical donor overlap. Hit 240 s guard before scoring all 338.')
    if line.startswith('| CC0 Analog 15f |'):
        line=line.replace('Runtime overlap unverified.','No preflight or runtime overlap receipt at latest check.')
    if line.startswith('| Unmapped | 59249035 |'):
        line=line.replace('Unmapped','Team fork').replace('Source version unverified','shubhidixit06/not-not-not-m @ 377098030. Exact diff unverified.')
    if line.startswith('| Unmapped | 59256542 |'):
        line=line.replace('Unmapped','M1 submission').replace('Source version unverified. Possible M1 attribution remains unconfirmed','krishnaanchal/casmi26-sub-m1-0512-fiora-h1n1 @ 377176452. Match to local v5 unverified.')
    if line.startswith('| Unmapped | 59249029 |'):
        line=line.replace('Unmapped','K2 submission').replace('Source version unverified','krishnaanchal/casmi26-sub-k2-0512-fioraneg @ 377061053.')
    if line.startswith('| Unmapped | 59248854 |'):
        line=line.replace('Unmapped','Team fork').replace('Source version unverified','shubhidixit06/katti-hi-hu @ 377095707. Exact diff unverified.')
    if line.startswith('A dash means') or line.startswith('**Required submission workflow.**'):
        continue
    out.append(line)
evidence="""
### How we make promotion decisions

**Exact submission-arm CV is missing for the historical rows above.** These rows currently establish public scores, source mappings and smoke health. Component benchmarks are informative, but the candidate pools, stage weights and merge logic can differ from the submitted notebook.

For each new arm, record the notebook version, fixed reference pipeline and candidate pool, cohort denominators, paired ΔMRR@25 and 1,000-resample 95% CI, matched-mass shuffled-spectrum control with coverage, and rescue/damage counts. A positive lower CI bound and a real-spectrum advantage on the paired control subset clear the offline ranking gate, subject to provenance, negative/seen-row damage and runtime checks. A smoke pass confirms execution. Public LB is recorded separately. If exact CV is unavailable mark the arm **CV PENDING**, even if it already scored publicly.

### Verified offline evidence and what it supports

| Experiment / evidence scope | Real MRR@25 and Δ | Paired 95% CI for lift | Blind evidence | Decision |
|---|---|---|---|---|
| M53 NLC-only, Fold0 + VT proxy, 338 / 238 | 0.417097 → 0.420363 (+0.003266) / 0.366362 → 0.370206 (+0.003844) | [0.000964, 0.005990] / [0.000839, 0.007420] | Blind Δ −0.000702 (286) / +0.000005 (204) | Small positive effect on this benchmark. Exact production-pipeline ablation pending. |
| M53 Formula with documentation, same proxy, 338 / 238 | 0.417097 → 0.520935 (+0.103838) / 0.366362 → 0.506042 (+0.139680) | [0.085297, 0.122727] / [0.115098, 0.162896] | Blind Δ +0.058688 (286) / +0.071544 (204) | Documentation prior also lifts shuffled results. Isolate clean formula before attributing gain. |
| M53 NLC + Formula with documentation, same proxy, 338 / 238 | 0.417097 → 0.529025 (+0.111928) / 0.366362 → 0.515976 (+0.149614) | [0.089975, 0.134405] / [0.123523, 0.178007] | Blind Δ +0.059389 (286) / +0.072472 (204) | Strong proxy result. Exact full-stack CV and no-LOTUS comparison pending. |
| Clean no-LOTUS formula, EXEC 55 | No result. Preflight 11.12 s. Stopped at deadline before all 338. | Unmeasured | Zero canonical overlap for donor spectra. Blind metrics unmeasured. | CV PENDING. Time the baseline replay or reuse a verified cached candidate trace. |
| M41 analog agreement, mass proxy, 543 / NP 246 | 0.001185 → 0.001191 (+0.000006) / 0.000370 → 0.000370 | [0, 0.000016] / [0, 0] | Blind MRR 0.001185 / 0.000370 | Failed promotion gate. M54 is the separate Fold0 + VT 338/238 test and remains pending. |
| M30 Scorer v1 vs v80, component shortlist, 338 / 238 | 0.397981 → 0.491555 / 0.436328 → 0.576722 | Unmeasured | Real−blind +0.329357 / +0.316762 | Component evidence only. L1 v8 scored 0.510 vs K0 0.512. |
| M34 Scorer v2 vs v80, component shortlist, 338 / 238 | 0.397981 → 0.576857 / 0.436328 → 0.660705 | Unmeasured | Real−blind +0.408915 / +0.389434 | Component evidence only. L2 v1 scored 0.511 vs K0 0.512. |
| M36 Scorer v3 vs v2, component shortlist, 338 / 238 | Δ +0.029567 / +0.050089 | [0.001779, 0.059346] / [0.013608, 0.086073] | Scorer comparison only; exact integrated arm unmeasured | Keep v3 as the strongest validated scorer candidate. Full blend and stage weights still need paired CV. |
| M21 FIORA negative panel, 52 | 0.941346 → 0.948718 locked-tail; 0.939103 unlocked | Unmeasured | Fine-tuned solo real−blind +0.318888 | Supports testing locked tail. This is not exact J/K2/M1 CV. |
| Job 2 GLACIER-CF + ICE vs stock + ICE, Iso174 | 0.663226 → 0.669619 (+0.006393) | [−0.004486, +0.017566] | CF+ICE blind MRR 0.510754 | Lower bound crosses zero. Keep stock GLACIER. |
| TPU v3+v4+v5 vs v3, component shortlist, 338 / 238 | 0.606178 → 0.615205 / 0.710794 → 0.715914 | Lower bounds not positive on required gate | Ensemble blind MRR 0.167609 / 0.293097 | Keep v3. |
| Job 3A/3B unified pipeline | CPU smoke 3 queries, 35 rows; full 338 candidate export not verified | Smoke only | Blind code path exercised on smoke | CV PENDING. This is the missing prerequisite for full-arm promotion claims. |

For M53, blind Δ is reranked minus baseline on the matched blind subset. For model rows labeled real−blind the difference is between the model on real and shuffled spectra. Compare these controls only within their stated scope. [Verbatim M53 output](audit_0520_refresh/M53_FORM_verified.txt) · [Public source audit](audit_0520_refresh/AUDIT.md)
"""
s='\n'.join(out).rstrip()+'\n\n'+evidence.rstrip()+'\n'+sep+tail
s=s.replace('**BAWANDAR best 0.512** ·','**Historical 0.512 anchor** ·',1)
marker='## Active Anchor & Leaderboard\n'
s=s.replace(marker,marker+'\n- **Best verified in the recorded submission snapshot: 0.516 (59249035).** Exact source-to-CV comparison is pending.\n',1)
s=s.rstrip()+"""

### CV ledger reconciliation and public source refresh

- Backfilled measured component and proxy metrics with explicit scope, blind-control definitions and promotion decisions. Exact full-pipeline 338/238/174 evidence remains pending.
- Clean no-LOTUS preflight and canonical donor-overlap checks passed. The 240 s deadline aborted scoring before the full 338 denominator. CC0 Analog 15f still RUNNING without a published preflight receipt at this check.
- Pulled 27 public sources, verified 399 compressed upstream cells and identical analog artifacts across 19 notebooks. Two principal 0.520 source groups differ by one NLC cell. FACS is the main independent tail idea. See audit_0520_refresh/AUDIT.md. No jobs launched.
"""
p.write_text(s,encoding='utf8')
print('Updated and verified ledger, evidence and chronological log')
