# Experiment and submission ledger

Last verified 2026-11-24, IST. The original authors' public scores are recorded separately from the scores on this account.

| Experiment | Source and version | Our Kaggle record | Result |
|---|---|---|---|
| E001 | [Heliosli V1, 368643985](https://www.kaggle.com/code/heliosli/casmi26-0-496-public-demo?scriptVersionId=368643985), upstream 0.496. Its scored version had private inputs. Forked [V3, 371488959](https://www.kaggle.com/code/heliosli/casmi26-0-496-public-demo?scriptVersionId=371488959). | [Saved V1, 372067152](https://www.kaggle.com/code/shubhidixit06/casmi-e001-heliosli-public-baseline?scriptVersionId=372067152) | Kaggle blocked submission due to six non-versioned attachments. The queued notebook run was cancelled at 0 seconds. No submission. |
| E002 | [Flexonafft Anchored Spectral Network V20, 371434426](https://www.kaggle.com/code/flexonafft/casmi26-anchored-spectral-network?scriptVersionId=371434426), upstream 0.495 | [Submitted V1, 372067903](https://www.kaggle.com/code/shubhidixit06/casmi-e002-anchored-spectral-baseline?scriptVersionId=372067903) | Succeeded with our account's public score **0.495**, verified on native Kaggle Submissions on 2026-11-21 at approximately 16:50 IST. E003 remains pending. |
| E003 | Rank-2 rescue using independent spectra that agree on one candidate. | [Private diagnostics](https://www.kaggle.com/code/shubhidixit06/casmi-e003-coverage-diagnostic) | Offline evaluator and real-data screens. The 512-structure cosine pilot yielded zero proposals. An experimental entropy overlay was subsequently submitted as V1, 372155937, on explicit user instruction. No measured validation MRR delta. |

[Competition submissions page](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/submissions)

## E001 and E002 context

E001 used dual T4, internet off and the pinned original Kaggle image dated 2026-10-22. Kaggle flagged `casmi26-rt-np`, `casmi26-joint-ranker`, `casmi26-m5-v2d`, `casmi26-frigid-e1`, `casmi26-rr-v3` and `casmi26-pxv2-deploy`. The input menu did not expose an enabled pin action for the inspected attachment.

E002 retained the upstream notebook code and credits, competition data, 11 dataset attachments and one notebook dependency (CASMI26 scorer train v80). Its normal commit uses the fast path, which can emit placeholder output. The source notebook's 362-second saved run is not a scoring runtime estimate. The hidden evaluation executes the full dual-T4 pipeline. Upstream overlay searches matching polarity, using a precursor window of 10 ppm plus 0.002 Da, at least four matched fragments, a cosine threshold of 0.75 in the executable code and a 0.90 existing-library protection threshold. It chooses the single best hit across scans. The notebook prose also mentions 0.80, which differs from the executable setting.

## E003 diagnostics

| Version | What ran | Observed result |
|---|---|---|
| [V1, 372079053](https://www.kaggle.com/code/shubhidixit06/casmi-e003-coverage-diagnostic/log?scriptVersionId=372079053) | Metadata coverage by precursor and view | Failed because train parquet has `inchikey14`, while test uses `molecule_id`. |
| [V2, 372079706](https://www.kaggle.com/code/shubhidixit06/casmi-e003-coverage-diagnostic?scriptVersionId=372079706) | Corrected grouping by connectivity and collision energy, internet off | 275,810 labeled connectivities. 201,641 with at least one precursor/adduct match. 233,657 with two or more energy sets, and 176,605 with compatible precursor evidence at two or more. This is metadata coverage before peak matching. |
| [V3, 372082261](https://www.kaggle.com/code/shubhidixit06/casmi-e003-coverage-diagnostic/log?scriptVersionId=372082261) | Deterministic 512-structure cosine screen. At least four matched fragments, two energy views, cosine ≥0.85 and margin ≥0.03. | Successful in 126.9 s. Zero proposals and zero correct proposals. This measures proposal yield at one threshold, not paired MRR or the entropy rule. |
| V4 | Bounded 128-structure recovery screen, Arrow filtering before pandas conversion. | Launched. See version history; final output not yet verified in this archive. |
| [V5, 372083119](https://www.kaggle.com/code/shubhidixit06/casmi-e003-coverage-diagnostic/log?scriptVersionId=372083119) | 128-structure funnel with per-scan counters at precursor, four-fragment and cosine stages. Tests agreement at ≥0.75, margin ≥0.03. | Succeeded in 102.9 seconds. Across 128 labeled structures, 872 usable distinct scans, 473 with precursor candidates and 283 with at least four matched fragments. Zero scans scored ≥0.75 or ≥0.85. Zero two-view proposals. |

GNPS dataset version ID 21911692 was attached to the diagnostics. Its peak weights are stored as square roots of relative intensity. The offline evaluator reconstructs intensities before applying its scoring transforms.

The offline evaluator passed synthetic checks for duplicate scans, agreement, rank-2 insertion, coverage ceiling and hold behavior. A leakage-audited, labeled holdout with full E002 inference and matched evaluation rows is still required for a paired MRR estimate. The proposed submission rule is ≥+0.002 MRR@25, gains on multiple molecules, and a positive lower paired 95% bootstrap bound. The pilot has not cleared that gate.


## E003 experimental leaderboard submission

[Submitted notebook V1, 372155937](https://www.kaggle.com/code/shubhidixit06/casmi-e003-entropy-agreement-rank2?scriptVersionId=372155937)

Confirmed in the competition submission list as Notebook Running on 2026-11-21. E002 also remained Notebook Running at this check, approximately five hours after submission. The new notebook is a fork of the exact saved E002 baseline, with one appended code cell (124 added lines, zero removed lines as shown in version history). The exact executable cell is preserved in the pinned Kaggle version.

The user explicitly requested continued execution and submission. The prior proposed offline validation gate was not satisfied. This submission is an unvalidated experiment, with no score improvement claim. The earlier zero-yield cosine screen does not establish entropy yield.

The overlay runs after the inherited pipeline in the hidden scoring rerun. It reads same-adduct GNPS references within 10 ppm, reconstructs raw relative intensities by squaring stored square-root peak weights, removes precursor-adjacent peaks, and uses weighted entropy with greedy one-to-one peak alignment. It requires at least four matched fragments, similarity ≥0.85, and a margin ≥0.03 over the next different canonical structure. Two distinct collision-energy views must agree on one structure. Duplicate spectral signatures are excluded. It inserts at rank 2 with canonical deduplication, at most 25 candidates and an assertion preserving the original first SMILES.

RDKit 2026.03.3 is asserted at scoring time. The overlay has a 600-second time budget, further reduced using the inherited session start to target at most 8.75 hours total. It writes submission_before_e003.csv and e003_audit.json. The appended cell defers execution during the inherited fast commit. Thus source compilation and saved-version acceptance do not establish successful full inference. Scoring result, actual proposal count, runtime and output audit remain pending.


## E004 neutral-mass promotion guard

Implemented and archived in [experiments/e004](../experiments/e004/README.md). [V1 diagnostic, 372162146](https://www.kaggle.com/code/shubhidixit06/casmi-e004-neutral-mass-promotion-audit?scriptVersionId=372162146) was saved and queued for dual T4 on 2026-11-21. This is COMMIT_MODE=smoke, invoking the inherited 12-molecule real inference path. No E004 leaderboard submission. The guard runs before library rank-1 insertion and retains the exact original list when the winning structure is incompatible with every consistent reliable neutral-mass view. Source-specific winner traces are saved in e004_audit.json.

Local checks passed under RDKit 2026.03.3, including synthetic mismatch through the actual writer, complete 25-slot restoration and disabled baseline parity. Real proposal yield, observed adduct audit, labeled residual calibration, representative paired MRR and locked-panel evaluation remain pending. E002 and E003 still had no account score at this execution's status check. An hourly continuation check is scheduled to inspect the queued run and continue the conditional submission workflow.


## Status check — 2026-11-21 approximately 16:50 IST

Native signed-in Kaggle Submissions confirms E002 V1/script372067903 **Succeeded, public score 0.495**. This is now our measured personal control, matching its upstream historical score. The listing shows submitted approximately six hours earlier; exact execution duration was not exposed in this check. E003 V1/script372155937 remains Notebook Running, posted approximately one hour earlier. E004 V1/script372162146 remains Queued for dual T4, output 0 B, posted approximately thirty minutes earlier. No diagnostic output exists yet to inspect and no E004 scoring slot was used. Continuation remains pending the worker. Chrome extension access was unavailable in this scheduled check; the existing signed-in cloud browser supplied the native Kaggle evidence. No jobs or final selections were changed.


## Status check — 2026-11-21 approximately 17:24 IST

Native Kaggle evidence remains E002 Succeeded, public 0.495; E003 Notebook Running; E004 V1/script372162146 Queued, dual T4, output 0 B. E004's Share control now explicitly shows public visibility, consistent with the latest user preference. No new notebook, submission or selection was created. Real candidate traces, processed-ID receipts and paired validation remain unavailable until execution. Continue waiting for the existing run.


## Status check — 2026-11-21 approximately 18:09 IST

Refreshed native Kaggle pages. E004 V1 remains Queued for dual T4 with 0 B output. E003 remains Notebook Running, posted approximately two hours earlier. E002 remains Succeeded at 0.495. No new outputs to evaluate, no new scoring submission and no jobs or final selections changed. The external worker queue remains the current dependency; the continuation check stays enabled.


## E004 terminal diagnostic decision — 2026-11-21 approximately 21:00 IST

V1/script372162146 succeeded in 1997.3 seconds on dual T4. execution_receipt.json confirms 12 real molecules, is_full_run=false, with 388 other rows filled by placeholders. The external overlay found zero hits and made zero promotions; e004_audit.json records zero vetoes and an empty trace list. **HOLD, no E004 leaderboard submission.** No real affected candidate satisfies the exploratory submission condition. No paired independent MRR or gain was measured. The inherited P5 tail kept its parent file after a 12-versus-400 smoke-ID assertion, so full P5 execution is also unverified by this diagnostic. See [detailed result](https://github.com/ShubhiDixit09/casmi/blob/main/experiments/e004/RESULT.md) and observed JSON receipts. E002 remains 0.495; E003 remains pending. The E004 checker is paused after the hold decision.


## E004 exploratory submission on renewed instruction — 2026-11-21

After the documented diagnostic HOLD, the user explicitly instructed continued execution and submission. Submitted the existing public E004 V1/script372162146, output submission.csv, through Kaggle's notebook submission workflow. Native competition Submissions confirmed a new E004 entry as **Notebook Running**. This consumes one scoring slot. No new code version was introduced. Kaggle reruns the notebook with the hidden dataset; the saved smoke CSV is not uploaded as a standalone prediction file.

Submission description discloses zero qualifying visible hits/vetoes and no validated MRR gain. This renewed exploratory action supersedes the earlier hold decision for this one run. E002 remains confirmed at 0.495. E003 still showed Notebook Running (approximately five hours after entry) at this check despite its completed saved notebook. E004 score and hidden proposal yield remain pending. Existing final selections were preserved.


## Hidden scoring check — 2026-11-21 approximately 21:42 IST

Refreshed the signed-in native competition [Submissions page](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/submissions). **E003 V1/script372155937 Succeeded with public score 0.495**, matching the confirmed E002 V1/script372067903 control (delta 0.000 at displayed precision). This is hidden scoring success, distinct from the previously completed saved commit. Proposal count, detailed hidden runtime and affected rankings were not exposed by this listing; equal displayed scores do not establish identical predictions.

**E004 V1/script372162146 remains Notebook Running**, listed approximately 26 minutes after submission. Its earlier 1997.3-second success applies only to the saved 12-molecule smoke diagnostic and is not a hidden scoring result. No E004 score is available yet. No submissions, reruns, final selections or unrelated jobs were changed. Keep the existing read-only checker enabled until E004 reaches a terminal outcome, then disable it.


## E005 execution preflight — 2026-11-21

Native Kaggle check confirmed E002 V1/script372067903 and E003 V1/script372155937 at 0.495. E004 V1/script372162146 remained Notebook Running, about 44 minutes after submission. E002 remains the control.

Inspected the exact E002 notebook source and saved Output tree. Its saved 344.4-second fast commit has no labeled final-candidate cache. Embedded runner.py asserts that INC_PANEL is absent. Its export_evidence.py exports frozen_candidate_evidence.parquet before the outer FR/P5 stages, so that file alone would not align with the final writer. The pinned FR checkpoint is documented as trained on competition train spectra and true structures; exclusions for any proposed validation panel have not been established. The outer network also loads train-dependent anchors. A faithful validation harness must adapt all of those paths, with original hidden-test behavior retained and P5 IDs aligned to the panel template. No representative panel, fold-safe baseline, energy-resolved candidate evidence or measured opportunity ceiling has been produced in this execution.

Implemented experiments/e005/evaluate.py for a future audited JSONL candidate cache. It computes the development opportunity ceiling, fits the specified C=1 paired logistic ranker, chooses among three development cutoffs, writes the frozen rule before locked evaluation and reports molecule-level bootstrap and affected reciprocal ranks. Local checks passed exact 25-slot swap/restoration semantics, protected leader preservation, +0.5 reciprocal-rank gain and connectivity split rejection. Compilation passed. This is evaluation infrastructure only. The existing-features ablation, official key computation and provenance audit remain upstream requirements. No E005 notebook, model, candidate-cache build or scoring submission has occurred. Decision remains HOLD pending the required real data and harness work, with zero leaderboard slots consumed.


## E005 real panel preflight — 2026-11-21

Recovered the full E002 rendered code cells and decoded the pinned embedded pipeline locally. The first source extraction was truncated at a 200,000-character per-item tool limit; chunked DOM extraction recovered the complete 529,382-character source cell. Embedded source decoded to 59 notebook cells. No source was executed against hidden data locally.

Created [E005 Labeled Panel Preflight V1/script372277512](https://www.kaggle.com/code/shubhidixit06/casmi-e005-labeled-panel-preflight?scriptVersionId=372277512), retaining E002's 13 input attachments. Its code is archived in experiments/e005/panel_preflight.ipynb. Saved run succeeded in 25.0 seconds on inherited dual T4. Metadata audit took 3.5 seconds. Competition train contains 275,810 connectivity keys. GNPS rebuild has 198,581 reference rows, with 189,864 rows and 142,527 unique metadata keys absent from competition train. Outputs are e005_external_panel_metadata.parquet and e005_preflight.json. These counts use supplied metadata keys and require official canonicalization and source/acquisition audit before panel selection. No labeled predictions, ranker fit, measured MRR comparison or E005 scoring submission exists.

PUBLIC VISIBILITY BLOCKER: Kaggle requires a saved version before making a new notebook public. Public sharing was selected and Save attempted before and after successful execution, but Kaggle returned 'Too many requests to UpdateKernelPrivacy. Please try again later.' The saved page still explicitly shows Private. Public-only preference remains unmet for this diagnostic due to the service rate limit. The final retry after the successful saved run also failed. Do not claim public visibility. Further notebook publication and the scoring workflow remain pending restoration of this setting. No leaderboard slot consumed. E002/E003 control remains 0.495 and E004 was still scoring at this session's check. Independent full-path validation-harness work remains incomplete.


## E003/E004 terminal hidden scoring receipt — 2026-11-22 approximately 03:01 IST

Refreshed the signed-in native [competition Submissions page](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/submissions). E004 V1/script372162146 **Succeeded with public score 0.495**. E003 V1/script372155937 also **Succeeded with public score 0.495**. E002 V1/script372067903 remains **Succeeded with public score 0.495**. Both experiments therefore have a displayed public-score delta of 0.000 against the control. Equal displayed scores do not establish byte-identical predictions or zero hidden interventions.

This is confirmation of successful hidden competition scoring, separate from E004's previously successful 1997.3-second, 12-molecule saved smoke diagnostic. Native listing shows E004 entered approximately six hours earlier; exact inference duration and hidden audit counts were not exposed in this check. No additional scoring submissions, reruns, final selections or unrelated jobs were changed. Both monitored entries are terminal, so the result checker is now being disabled as requested.


## Account submission reconciliation · 24 November 2026 IST

The signed-in Kaggle Submissions page with the All filter listed 12 successful scoring entries. The table follows the displayed newest-first order. Both leading versions earned 0.505 on this account. Three earlier entries are repeated here to give one complete snapshot. E001 and the E005 panel preflight were not scoring entries.

| Submitted notebook | Version | Personal public MRR@25 |
|---|---|---:|
| weanywaysball | [V2 · 373057798](https://www.kaggle.com/code/shubhidixit06/weanywaysball?scriptVersionId=373057798) | 0.505 |
| good boy | [V3 · 373056331](https://www.kaggle.com/code/shubhidixit06/good-boy?scriptVersionId=373056331) | 0.505 |
| Public Inference Pipeline — v4 Final | [V1 · 373019229](https://www.kaggle.com/code/shubhidixit06/mumma-ji?scriptVersionId=373019229) | 0.477 |
| notaims | [V1 · 372942191](https://www.kaggle.com/code/shubhidixit06/notaims?scriptVersionId=372942191) | 0.487 |
| casmi26 exp329 sovereign 0501 apex fusion | [V1 · 372726970](https://www.kaggle.com/code/shubhidixit06/casmi26-exp329-sovereign-0501-apex-fusion?scriptVersionId=372726970) | 0.500 |
| iitbCSonly | [V1 · 372726638](https://www.kaggle.com/code/shubhidixit06/iitbcsonlyy?scriptVersionId=372726638) | 0.501 |
| CASMI26 · APRIOR Weight 0.65 + UNIQ | [V1 · 372620846](https://www.kaggle.com/code/shubhidixit06/casmi26-my3?scriptVersionId=372620846) | 0.499 |
| casmi26-my2 | [V1 · 372613054](https://www.kaggle.com/code/shubhidixit06/casmi26-my2?scriptVersionId=372613054) | 0.477 |
| casmi-e064- my | [V1 · 372610325](https://www.kaggle.com/code/shubhidixit06/casmi-e064-my?scriptVersionId=372610325) | 0.500 |
| E004 Neutral Mass Promotion Audit | [V1 · 372162146](https://www.kaggle.com/code/shubhidixit06/casmi-e004-neutral-mass-promotion-audit?scriptVersionId=372162146) | 0.495 |
| E003 Entropy Agreement Rank2 | [V1 · 372155937](https://www.kaggle.com/code/shubhidixit06/casmi-e003-entropy-agreement-rank2?scriptVersionId=372155937) | 0.495 |
| E002 Anchored Spectral Baseline | [V1 · 372067903](https://www.kaggle.com/code/shubhidixit06/casmi-e002-anchored-spectral-baseline?scriptVersionId=372067903) | 0.495 |

[Account submissions](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/submissions)
