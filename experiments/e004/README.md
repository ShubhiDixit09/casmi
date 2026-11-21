# E004 implementation and recovery

The experiment is implemented. Its first Kaggle diagnostic is [V1, script 372162146](https://www.kaggle.com/code/shubhidixit06/casmi-e004-neutral-mass-promotion-audit?scriptVersionId=372162146). It was queued on 2026-11-21 for dual T4. No E004 leaderboard submission has been made.

## Exact scope

The fork starts from E002 V1, script 372067903. The only ranking intervention is a veto before external-library promotion. Baseline similarity, scan/reference traversal, strict best-score replacement, confidence protection and subsequent ranking stages are preserved. A rejected winner leaves the original list intact. The unchanged 25th item survives. No runner-up is promoted. Nine explicit adduct spellings are mapped. Unknown forms, unsafe candidate chemistry, uninterpretable winning scan and conflicting neutral masses preserve the baseline decision.

The first commit changes COMMIT_MODE from fast to smoke to run actual inference on the inherited visible 12-molecule subset. Other visible rows may contain placeholders. The guard overlay itself examines the visible competition test parquet. Distinguish processed IDs in execution_receipt.json/effective_query_spectra.parquet from placeholder rows before interpreting traces. Smoke does not establish fold-safe MRR or hidden-test yield.

All library winners at or above the inherited threshold are saved in e004_audit.json with original ordered candidates, hypothetical baseline insertion, source, winning precursor/adduct, score, matched peak count, inferred neutral views and decision. submission_pre_apex_extlib.csv is the inherited pre-insertion snapshot. Later FR/P5 stages may alter the tail, so the overlay audit alone does not constitute a paired final-list MRR comparison. References keep their original provenance semantics. MassBank's generated precursor remains explicitly synthetic.

## Reproduce

Run with Python, numpy, pandas, pyarrow and RDKit 2026.03.3.

    python experiments/e004/build_cell.py
    python experiments/e004/check_guard.py

The builder asserts each baseline source edit occurs exactly once. overlay_cell.py is a standalone replacement for E002's external overlay cell. baseline_overlay.py archives that original rendered code. Retain upstream notebook credits and dataset licences.

Regression passed locally under RDKit 2026.03.3. It exercises nine adduct forms in both supported polarities, unknown metadata, ambiguous charged/salt structures, conflicting views, disabled baseline parity and a synthetic sodium/proton mismatch through both actual CSV writers. Exact preservation of the 25 original candidates was verified. These synthetic checks do not measure competition performance.

## Pending

Wait for the diagnostic worker, inspect logs and audit files, then follow docs/E004_MASTER_PROMPT.md. Real adduct frequencies and labeled residual calibration remain pending. The mapping is provisional until checked against observed strings. The prompt's representative split, baseline replay, official paired metric and bootstrap remain pending. No locked labels have been opened.

E002 and E003 were both still Notebook Running at the start of this execution, with no account score available. E003's event also appeared queued. Avoid interpreting that display as successful inference.

An hourly continuation check has been scheduled for up to twelve checks. It should recover this notebook, inspect results, fix recoverable failures and follow the existing conditional submission instructions. Disable it upon completion or a concrete blocker requiring user action.


## E004 terminal diagnostic decision — 2026-11-21 approximately 21:00 IST

V1/script372162146 succeeded in 1997.3 seconds on dual T4. execution_receipt.json confirms 12 real molecules, is_full_run=false, with 388 other rows filled by placeholders. The external overlay found zero hits and made zero promotions; e004_audit.json records zero vetoes and an empty trace list. **HOLD, no E004 leaderboard submission.** No real affected candidate satisfies the exploratory submission condition. No paired independent MRR or gain was measured. The inherited P5 tail kept its parent file after a 12-versus-400 smoke-ID assertion, so full P5 execution is also unverified by this diagnostic. See [detailed result](https://github.com/ShubhiDixit09/casmi/blob/main/experiments/e004/RESULT.md) and observed JSON receipts. E002 remains 0.495; E003 remains pending. The E004 checker is paused after the hold decision.
