# E007: leader-preserving tail fusion

E006's proposed atom-site challenger did not establish a gain. This experiment instead tests recovery of complementary tail-order evidence that later overlays displaced.

## Frozen action

Preserve every final first guess, the exact final molecule IDs, and each final candidate set. For candidates at ranks 2–25, blend final ranks and the same-run `submission_e006_control.csv` intermediate with equal reciprocal-rank weights and denominator offset k=3. That intermediate is archived immediately before the inherited Engine-2 rank-2 insertion. Candidates absent from the intermediate receive no reference vote. Ties use final order. No truth labels are read during inference. Duplicate baseline identities leave that row unchanged with an audit entry.

`apply_tail.py` checks schemas, ID coverage, width, unchanged first guess and candidate sets, then writes atomically. `run_inference.py` executes the complete archived 0.505 writer on actual competition inputs before applying the blend. It forces full visible rehearsal, so a saved run does real inference rather than writing fast-commit placeholders. The official hidden run will execute again for scoring.

## Evidence and limits

The 32-molecule external panel had baseline MRR 0.5053649749. Equal tail fusion produces 0.5440104167: nine wins and zero losses. Five-fold scaffold-grouped outer validation, selecting weights using only the other groups, yields 0.5430059524, a mean increase of 0.0376409774, with nine wins, no losses, and eight improved scaffolds. Its exploratory scaffold-bootstrap interval is [0.01155, 0.06736]. The complete per-query and per-fold results are in results/cached_tail_cv.json.

This panel had already been inspected during hypothesis development. These are exploratory results, not an untouched evaluation or an official Kaggle score. The panel is small, exposure to pretrained models is uncertain, the stage-to-key diagnostic had seven unmapped reference guesses, and the hidden distribution may differ. The selected mixture keeps half of the final-stage evidence rather than replacing the tail completely. A score improvement remains unverified.

Four local invariants pass: disabled equality; first-guess preservation; exact candidate-set preservation; and expected reference ordering. The generated Kaggle script is 513225 characters with SHA256 `9dd9fa8d05be6408ff02e377a2e24fa01541d84b918e44441090ed9a807d28ba`. Its full length and endpoints were checked by copying the actual editor contents back through the UI. Build it using `python experiments/e007/build_entry.py`.

## Execution status

A separate notebook, **CASMI E007 Leader Preserving Tail Fusion**, was prepared with all 13 inherited inputs. Save & Run was rejected by Kaggle's two-batch-GPU-session cap. The observed occupying jobs were NTL GPT Capture Fusion Audit V1 and NTL E159 Development Capture V5, both queued. Neither was cancelled by this workflow. No E007 completed inference, official submission, or score exists yet. User choice about cancelling the older queued NTL V5 is pending. Scheduled checks remain disabled at the user's request.

Next: obtain capacity, launch full inference, inspect e007_inference_status.json and e007_tail_receipt.json, verify exact competition output coverage, then submit the final inference notebook and record the official score. Never submit the E006 external-study CSV.

## Latest user instructions and execution state

All notebooks created in this workflow and all future notebooks must be **PRIVATE**, superseding the earlier public-notebook preference. On 24 November, the E006 validation notebook, E006 Completed Evidence Audit, and E007 Leader Preserving Tail Fusion were switched to private through Kaggle's sharing settings. E007's Private selected state was rechecked after saving. E007 Version 1 is a **Quick Save of source only**, not a successful inference run. Its complete 513225-character entry script was verified against the expected length and endpoints before save. The E006 Completed Evidence Audit V2 CPU commit completed successfully and preserves the E007 exploratory comparison.

The user chose **keep both NTL jobs; wait**. Do not cancel NTL GPT Capture Fusion Audit V1 or NTL E159 Development Capture V5 to free capacity. E007's GPU Save & Run was rejected by the session cap, so no E007 inference or official submission is pending scoring. Wait for capacity and then launch the private E007 notebook at https://www.kaggle.com/code/shubhidixit06/casmi-e007-leader-preserving-tail-fusion/edit . Keep scheduled checks disabled. Continue updating this repository with actual receipts and official scores.

Subsequent capacity recheck: another E007 Save & Run request was rejected by the same two-batch-GPU cap. NTL E159 Development Capture V5 had advanced to running (6 minutes observed); NTL GPT Capture Fusion Audit V1 remained queued. Both were preserved per user instruction. E007 remains a private source-only V1, awaiting an available GPU slot; no V2 inference launch succeeded.

## Latest confirmed launch — 24 November 2026

E007 **Version 2 / script373423352** was accepted via Save & Run All and is **QUEUED** for GPU T4 x2. Confirmed private in the viewer. Exact run: https://www.kaggle.com/code/shubhidixit06/casmi-e007-leader-preserving-tail-fusion?scriptVersionId=373423352 . This supersedes the earlier capacity-blocked status. Do not launch duplicates. There are no execution logs or completed outputs yet at this checkpoint. NTL jobs were not stopped. Scheduled checks remain disabled. Next inspect this exact run's status/logs, address any error, then validate e007_inference_status.json and tail invariants before authorized competition submission. No E007 official submission or score is claimed.

## Submitted — 24 November 2026 evening IST

Private E007 V2/script373423352 completed successfully in 11995.7 seconds (~3h20m). Verified 400 molecules, 25 candidates per row, official RDKit 2026.03.3, zero duplicate identities, zero tail-overlay first-guess changes and zero candidate-set changes. Full inference receipt is in experiments/e007/results/v2_inference_receipt.json. Final CSV SHA256: 3fbaa8e8d0e44c945e2506ea5d2a6e106d0c10f6acb85f4cb38cce7a490cf9bb.

Submitted this exact Version 2 and submission.csv to Enveda CASMI26 through the notebook submission dialog. Kaggle navigated to https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/submissions and confirmed a new top row: **CASMI E007 Leader Preserving Tail Fusion - Version 2**, status **Notebook Running** (21 seconds elapsed at observation). This is the official hidden scoring rerun, not the completed visible rehearsal. No official score yet. Do not submit again; check this existing submission on the next continuation. Notebook remains private; scheduled checks remain disabled. The submission description was left blank after the optional-description browser action stalled; acceptance was confirmed on the competition submissions page.
