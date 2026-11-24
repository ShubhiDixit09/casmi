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
