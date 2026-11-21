# E004 V1 result and hold decision

Verified 2026-11-21 around 21:00 IST through the signed-in native Kaggle viewer.

[Public notebook V1, script372162146](https://www.kaggle.com/code/shubhidixit06/casmi-e004-neutral-mass-promotion-audit?scriptVersionId=372162146) succeeded in 1997.3 seconds (33 minutes 17 seconds), excluding queue time, on dual T4. No E004 leaderboard submission was made. The run used COMMIT_MODE=smoke.

The external overlay audit reports 400 output molecules, zero qualifying library hits, zero promotions and zero guard vetoes. Its e004_audit.json has pipeline_done=true, records=[] and vetoes=0. Thus this run produces no real example meeting the exploratory-submission condition. Decision is HOLD with zero leaderboard slots consumed. This does not establish the rule's performance on the hidden test or a representative independent panel.

execution_receipt.json reports is_full_run=false, processed_molecules=12 and source SHA d1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88. The inherited scorer's e004_verification.json (its E004 name predates our experiment) independently lists 388 placeholder rows out of 400 and these processed IDs:

m_005e53, m_006153, m_00b5aa, m_01e922, m_0259d4, m_02d188, m_0318b5, m_043e86, m_050bf1, m_05b52e, m_068354, m_06e13d.

Both sources report 12 real processed molecules. Do not score the whole 400-row output as validation. No candidate trace exists because there were zero qualifying winners before the guard.

## Adduct observations

Across 1213 visible scans the counts were [M+H]+ 959, [M-H]- 193, [M+CH2O2-H]- 31, [M+Na]+ 22, [M+NH4]+ 4, [M+K]+ 2 and [M+Cl]- 2. The implemented map covers 1180 scans. The 31 formic-acid spellings and two chloride scans are currently unmapped and preserve E002. Water-loss forms have synthetic coverage only in this visible panel. No mapping or thresholds were adjusted after this observation.

## Downstream fallback

The inherited P5 tail ran Engine 1 successfully on 12 smoke molecules (104 new rows, 12 changed parents, n_err=0, 150.5 seconds) but retained its parent file after AssertionError('p5tail: Engine 1 rerun molecules differ from the submission'). Its PIPELINE_DONE branch compares the 12 smoke IDs to all 400 submission IDs. This is an inherited smoke/full-list mismatch downstream of the guard, so the notebook succeeded through its existing fallback. FR reported applied and P5 selftest passed. This limits end-to-end P5 verification in the diagnostic. It does not explain zero library matches, which were observed before P5. Avoid rerunning this zero-yield guard unchanged merely to reproduce the same evidence.

## Remaining evidence

A representative independent panel with full paired final lists, label residual calibration, held-out true-candidate rejection, official MRR and bootstrap was not produced. Existing pretrained and train-anchor overlap prevents treating the visible smoke as independent validation. Candidate-generation versus ranking error attribution likewise needs labels aligned to full cached candidate pools. The next score-improvement experiment should establish that diagnostic before choosing a larger generator or another reranker. No improvement is claimed here.

E002 is our confirmed public control at 0.495. E003 script372155937 remained Notebook Running at this check, approximately five hours after entry. No final selections or unrelated jobs were changed. The E004 continuation checker is being paused after recording this hold decision. E003's result remains pending.
