# E006 leader challenger

Personal control: [good boy V3 / script373056331](https://www.kaggle.com/code/shubhidixit06/good-boy?scriptVersionId=373056331), verified public score **0.505**. Upstream authors and source hashes are retained in the archived notebook and source_manifest.json.

## Current status — 24 November 2026

Implementation recovered. The previous draft runtime reset and its temporary results were lost. Source survived. The corrected 32-molecule saved study is installed in the [public E006 editor](https://www.kaggle.com/code/shubhidixit06/casmi-e006-validation-capture/edit), but its Save & Run request was blocked by Kaggle's two-batch-GPU-session cap. No successful new commit launch or score improvement is claimed. No E006 competition submission has been made.

## Implemented

- Exact archived full control replay, including final postprocessing, candidate capture with official RDKit identity, and explicit routing of every independently located test file.
- Training-key and external in_train_structure quarantine; attached GNPS/MassBank metadata exclusions. Canonical reference and checkpoint exposure remain uncertain.
- Bounded single-edit atom mappings, reference fragment atom assignments, acquisition deduplication, precursor/adduct checks, one-to-one peak matching, localization evidence, and bounded feature extraction.
- Three comparisons: baseline evidence, atom-site evidence, and deterministic shuffled-site evidence. Pairwise logistic preferences use equal query weights, scaffold-separated fit/dev/locked partitions, an abstention option, frozen thresholds, and paired molecule/scaffold bootstrap intervals.
- Exploratory fitting is permitted when provenance is incomplete and clearly labelled. Such a result does not silently become a verified validation result.
- Truth-free deployment code verifies model hashes, candidate identities, exact baseline order, and feature dimensions before an atomic CSV replacement.
- saved_study.py runs synchronously inside a saved Kaggle commit and removes the competition-train symlink before output publication. This is a validation study with synthetic query IDs: **never submit its submission.csv to the competition**.

## Next execution

1. Wait for a batch GPU slot, then Save & Run the corrected E006 script on the inherited dual-T4 inputs.
2. Inspect e006_saved_study_status.json, e006_pilot_report.json, and each e006_caches/*/evaluation/evaluation.json. Record failed stages explicitly.
3. Compare site against both base and shuffled controls. Check sample size, coverage, affected molecules, uncertainty, and unresolved exposure. Do not infer a leaderboard gain from an oracle ceiling.
4. If a usable frozen rule emerges, build a separate public inference notebook on actual competition test IDs, execute the complete writer plus frozen challenger, verify output schema and runtime, then submit and record the official score. Otherwise revise from the measured failure mode.

The old 120-molecule cache had MRR 0.9163 and substantial training-exposure uncertainty. It was from an older pipeline and cannot prove improvement over the 0.505 control. The earlier eight-molecule routing attempt reached the outer postprocessing but revealed incorrect input routing in four stages; it is not a completed independent evaluation.

Run targeted checks: `python -m unittest discover -s experiments/e006 -p 'test_*.py'`.

## Latest launch attempt — 24 November 2026, about 11:10 IST

After the user freed a slot, Chrome was reconnected, the stalled duplicate editor closed, and the embedded source payload reformatted into shorter adjacent Python string literals to reduce editor rendering pressure. The code payload and checksum are unchanged. The corrected script remains in the saved Kaggle draft.

A fresh Save & Run All request was rejected again with `Maximum batch GPU session count of 2 reached`. At the last observed check, `Spectra to Structures: 14-Layer Ranking` was cancelled, while `my9999` and `casmi26-0.486-public` occupied both batch GPU slots. These are observations from that check, not a continuously refreshed status. Neither run was stopped by this workflow. The E006 batch launch remains unconfirmed; there is no new E006 version ID, official submission, or score to report. The +2 through +7 hour checks have not been scheduled because the corrected saved study has not started. TinyFish lists only a Google sign-in on its Default profile; Kaggle authentication is still unconfirmed.

Keep this branch updated with each material code change, launch receipt, failure, completed validation result, inference version, official submission, and score. Preserve failed experiments and distinguish measured results from hypotheses.

## Confirmed saved run — 24 November 2026, 11:18 IST

The GPU capacity blocker cleared. **E006 Version 2 / script373350641 is confirmed running on GPU T4 x2**, via Save & Run All:
https://www.kaggle.com/code/shubhidixit06/casmi-e006-validation-capture?scriptVersionId=373350641

Startup logs confirm the compressed payload checksum passed, external audit executed, outer cells 1, 2, 5, 6, and 7 completed, official RDKit 2026.03.3 installed, scorer v80 bundle loaded, and the inherited main pipeline entered its datasets/prior initialization. The external census now reports 110 outside-training keys and 58 keys / 73 spectra outside attached-library metadata after the training-flag quarantine. The study requests up to 32 eligible molecule identities after adduct/peak filtering; completed output will establish the exact count. Checkpoint exposure and representativeness remain unverified. No improvement, final inference run, or official submission is claimed at launch.

Expected outputs: e006_saved_study_status.json; e006_pilot_report.json; e006_capture; e006_caches/{base,site,shuffle}/evaluation. Never submit the synthetic external-query submission.csv. Continue with measured variant comparison, then a separate actual-test inference run if warranted, then official submission and score logging.

Follow-up checks successfully scheduled for 24 November 2026 at 13:18, 14:18, 15:18, 16:18, 17:18, and 18:18 IST (+2 through +7 hours from the saved launch). The task checks results and continues authorized implementation/submission when available access permits. This confirms scheduling, not authenticated TinyFish Kaggle access or a guaranteed submission. The Default profile's Kaggle sign-in remains unconfirmed.

Scheduling correction: the user subsequently requested **no scheduled checks**. The temporary E006 automation has been disabled. No automatic continuation is scheduled; the saved Kaggle run itself was left untouched.

## Completed E006 and next experiment

V2 completed successfully in 3025.2 seconds (about 50 minutes), 2026-11-24 05:48:45–06:39:03 UTC. Its 32-query baseline MRR was 0.5053649749, 13 rank-1 hits and 25 top-25 hits. All three challenger variants selected abstention and showed zero change. The locked split contained only four already-correct leaders; it cannot support an improvement claim. Atom-site score differences were finite in only 23 of 1,475 challenger pairs. Six of seven absent truths were absent from the broader union too. See results/v2_study_status.json and results/v2_completed_diagnosis.json.

E007 tests a different, narrowly scoped hypothesis: recover tail evidence from the pre-rank2-overlay intermediate submission_e006_control.csv while retaining the final pipeline's first guess and complete candidate set. Rank fusion with k=3 and frozen equal weights improves this already-inspected panel from 0.505365 to 0.544010 (9 wins, 0 losses). Grouped outer cross-validation selecting weights on the other groups yields 0.543006 (delta +0.037641), 9 wins, 0 losses across 8 improved scaffolds, exploratory scaffold-bootstrap interval [0.01155, 0.06736]. This is post-inspection exploratory evidence, not a new untouched holdout, not an official Kaggle score, and not proof of generalization. The conservative 0.5 mixture is chosen over total restoration. Code, tests, and the complete per-query receipt are in experiments/e007. Four tail invariants pass locally. A separate inference notebook is being launched; do not submit E006 external-query outputs.

## Latest user instructions and execution state

All notebooks created in this workflow and all future notebooks must be **PRIVATE**, superseding the earlier public-notebook preference. On 24 November, the E006 validation notebook, E006 Completed Evidence Audit, and E007 Leader Preserving Tail Fusion were switched to private through Kaggle's sharing settings. E007's Private selected state was rechecked after saving. E007 Version 1 is a **Quick Save of source only**, not a successful inference run. Its complete 513225-character entry script was verified against the expected length and endpoints before save. The E006 Completed Evidence Audit V2 CPU commit completed successfully and preserves the E007 exploratory comparison.

The user chose **keep both NTL jobs; wait**. Do not cancel NTL GPT Capture Fusion Audit V1 or NTL E159 Development Capture V5 to free capacity. E007's GPU Save & Run was rejected by the session cap, so no E007 inference or official submission is pending scoring. Wait for capacity and then launch the private E007 notebook at https://www.kaggle.com/code/shubhidixit06/casmi-e007-leader-preserving-tail-fusion/edit . Keep scheduled checks disabled. Continue updating this repository with actual receipts and official scores.
