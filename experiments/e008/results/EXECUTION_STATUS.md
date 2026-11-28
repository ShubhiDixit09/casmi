# E008 execution receipt — 28 November 2026

Status: **CPU inventory completed; experiment NOT validated; no E008 inference version or submission.**

The user's updated instruction selects the team's scored 0.510 control instead of the 0.509 handoff parent. This does not change the minimum requested score of 0.511 or the stretch target 0.521. Neither has been achieved by E008.

## Exact control

- Account used: shubhidixit06. Team: BAWANDAR.
- Control: Krishna Anchal, `[LB 0.51+]casmi2-kmax-1`, V1, script **374873330**, displayed score **0.510**. Private. Saved preview runtime 485.8 seconds, GPU T4 x2.
- Original comparison: Krishna's V1 **373356014**, score **0.509**, saved preview 438.1 seconds.
- Rendered DOM code exports: 24 ordered code cells each. 23 match exactly. The last cell changes VT_RULE kmax from 10 to 1, with an explanatory comment. The embedded VT modules and all other exported code are identical. This is **code comparison**, not attachment-version equivalence or hidden prediction parity.
- Code export hashes are in `parent_manifest.json`. They hash rendered code text, not an unavailable raw notebook download. Markdown and settings are outside that export.
- Preserve credits to Koushik Rudra, Ishan Karnick and all earlier native notebook contributors. These diagnostic notebooks do not replace the parent inference notebook.

## Executed CPU diagnostics

1. `CASMI E008 CPU Reserve Audit 0510`, V1 **375150510**: failed after 91.7 seconds. The inventory assumed every donor had submission.csv. Failure retained; no score or submission.
2. Same notebook V2 **375152450**: successful, CPU, internet off, private. Computation 82.408 seconds. Installed official RDKit 2026.03.3. Handles missing donor exports explicitly. Caveat: the analog request URL resolved to latest V11 **374400329**, not scored V9. This attribution is corrected in `e008_inventory.json`.
3. `CASMI E008 Analog V9 CPU Audit`, V1 **375156754**: successful, 72.9-second notebook runtime, 64.601 seconds computation, CPU, internet off, private. Created directly from scored V9's output page. Editor sourceId **373647432** was observed; Check for updates offered V9 -> V11. The control and starter were also attached. Results: `exact_donor_inventory.json`.

URLs:

- https://www.kaggle.com/code/shubhidixit06/casmi-e008-cpu-reserve-audit-0510?scriptVersionId=375152450
- https://www.kaggle.com/code/shubhidixit06/casmi-e008-analog-v9-cpu-audit?scriptVersionId=375156754

## Measured reserve inventory

| Export | CSV rows | VT records | Capped outside-list candidates | Pre-VT dummy rows | Missing required snapshots |
|---|---:|---:|---:|---:|---|
| 0.510 control 374873330 | 400 | 12 | 144 | 400 | pre-UNIQ CSV; frozen candidate evidence |
| 0.509 original 373356014 | 400 | 12 | 144 | 400 | pre-UNIQ CSV; frozen candidate evidence |
| Krishna starter 373464620 | 400 | 12 | 144 | 0 matching the specific fast-commit dummy sequence | pre-UNIQ CSV |
| Analog V9 373647432 runtime mount | 0 usable | 0 usable | 0 available | not applicable | all required prediction files |

The original `vt_core.merge` reproduces **12/12 saved preview lists** for each of the 0.510 and 0.509 controls. This is preview merge parity only. All 400 control base rows are placeholders; the 12 VT computations are genuine VT computations on top of those placeholders. No full-parent MRR is inferred.

The reserve cap is 12 identities per molecule, deduplicated with stereo removal, tautomer canonicalization and the first InChIKey block under official RDKit 2026.03.3. `smiles` preserves upstream order. No 50-entry structure array was zipped with a 40-entry neural score array.

Starter receipts say **12 processed molecules, 388 placeholder rows, is_full_run=false**. Its missing pre-UNIQ snapshot prevents verification of the deployed eligibility stratum. The exact V9 web output viewer lists submission.csv and other predictions, but its attached runtime mount did not expose those files. It would be incorrect to infer that V9 never produced predictions.

## Donor overlap and development headroom

Every pair has **zero verified full-path IDs in common with the control**. Top-1 agreement, top-5/top-25 identity Jaccard and new correct identity counts are **unmeasured**, not zero. The 144 candidates are candidates, not correct rescues.

Development molecules evaluated with a full parent: **0**. Locked confirmation molecules: **0**. Recoverable previously missing truths, optimistic rank-2 gain, E008 MRR, controls and confidence intervals: **unmeasured**. The old 32 E006/E007 cases were not reused as confirmation.

## Gates and remaining work

**Do not submit E008 from these outputs.** The task is not complete beyond inventory/source comparison. No frozen rescue rule, full-parent replay cache, independent development/confirmation cohort, runtime benchmark or qualified inference notebook has been produced. Do not interpret this receipt as a failed recovery experiment: its predictive hypothesis has not yet been tested.

Next required work is to implement and execute the routed 0.510 replay with full stage receipts, including pre-UNIQ capture, then compute the labeled eligibility-filtered ceiling on a screened cohort. Only then develop/freeze the three-margin rule, run independent confirmation and controls, benchmark runtime, audit active dependency provenance and rehearse real inference. Missing scorer/dependency provenance and unknown training exposure remain open.

The inherited four E008 regression tests passed locally; this does not validate chemical fragment behavior, metric parity or real inference.

At the first live check BAWANDAR was 208/6,169, best 0.510, 39 entries; leader 0.562; rank 24 at 0.521. Public-score-sorted notebook catalog showed two 0.511 entries (Koushik Rudra and jiyuhao1213). Three existing team runs were pending: 375141572, 375103434, 375103620. These were not cancelled, duplicated or modified. See the live snapshot for the check time; ranks can change.

No final selections changed. No restricted spectra or large data inputs were copied to GitHub; query structures and complete stage receipts remain in private Kaggle outputs.

Final live refresh: BAWANDAR **218/6,169**, best **0.510**, leader **0.562**, highest displayed public notebook score **0.511**. All three listed team submissions remained running. No new team score or E008 score was recorded.
