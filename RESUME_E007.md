# Resume CASMI E007 — 24 November 2026

## Start here

Repository: ShubhiDixit09/casmi. Branch: e006-leader-challenger. Draft PR: https://github.com/ShubhiDixit09/casmi/pull/1 . Work is on this branch, not all on main.

Private launch-ready notebook: https://www.kaggle.com/code/shubhidixit06/casmi-e007-leader-preserving-tail-fusion/edit . Version 1 is a Quick Save of complete source only. It has NOT completed inference. The 13 inherited inputs and dual-T4 configuration are retained. No E007 competition submission or official score exists.

## User constraints

- All notebooks created now and later must be PRIVATE. E006 validation, completed evidence audit, and E007 were switched to private.
- Do not cancel either NTL job to make room. User chose keep both and wait.
- NO scheduled checks or reminders. Temporary E006 automation was disabled.
- Continue updating GitHub with code, receipts, run IDs, errors, submissions, and actual official scores.
- Implementation, Kaggle execution, and eventual submission are already authorized.

## Evidence already saved

E006 V2/script373350641 completed successfully in 3025.2 seconds. Saved run: https://www.kaggle.com/code/shubhidixit06/casmi-e006-validation-capture?scriptVersionId=373350641 . Its outputs contain final candidate caches, intermediate CSVs, labels, spectral evidence, and receipts. Do not rely on draft-runtime working files.

Tracked receipts: experiments/e006/results/v2_study_status.json and v2_completed_diagnosis.json. E006 had baseline external-panel MRR 0.5053649749 across 32 molecules. Base/site/shuffled challengers all abstained. Four locked queries were already correct at rank 1; site differences covered only 23/1475 challenger pairs. This did not establish a new model gain.

E007 uses final-leader-preserving reciprocal-rank tail fusion, equal weights, k=3, referencing same-run submission_e006_control.csv. It retains every final candidate identity and first guess. On the already-inspected panel: 0.5440104167 versus 0.5053649749, nine wins, no losses. Grouped outer CV: 0.5430059524. This is exploratory evidence, NOT an official Kaggle score or an untouched holdout. Full receipt: experiments/e007/results/cached_tail_cv.json.

## Source recovery

Tracked E007 files: tail_fusion.py, apply_tail.py, run_inference.py, validate_cached.py, test_tail_fusion.py, build_entry.py, README.md. The archived control, source manifest, replay.py and capture.py are in experiments/e006. Four E007 invariants passed. Earlier E006 tests passed (10).

Rebuild the self-contained Kaggle source with `python experiments/e007/build_entry.py`. Expected entry: 513225 characters, SHA256 9dd9fa8d05be6408ff02e377a2e24fa01541d84b918e44441090ed9a807d28ba. Full editor contents were copied back and length/endpoints checked. Baseline credits are preserved in the archive. No fitting labels are read by the inference entry.

## Resume steps once capacity is available

1. Inspect active Kaggle events. Last check showed NTL E159 Development Capture V5 running and NTL GPT Capture Fusion Audit V1 queued; this is a historical observation, refresh it. Leave both untouched.
2. Open the private E007 editor. Save Version -> Save & Run All (Commit), NOT Quick Save. Verify an actual new version appears as running/queued and record its scriptVersionId. Prior launch attempts were rejected by the two-batch-GPU-session cap and did not create successful inference runs.
3. Inspect startup logs: payload checksum, actual competition input directory, official RDKit 2026.03.3, full archived writer. The entry forces full visible rehearsal instead of fast-commit dummy output.
4. On completion inspect e007_inference_status.json, e007_tail_receipt.json, e007_capture/capture_receipt.json, and submission.csv. Verify exact sample ID coverage, zero first-guess changes, zero candidate-set changes, width and identity checks, and no stage error. Record source/run hashes.
5. Submit the successful E007 inference version to Enveda CASMI26. Kaggle will execute the hidden scoring run. Record submission ID, status, and actual score in GitHub. No leaderboard gain is guaranteed.
6. NEVER submit E006's external-study submission.csv: its molecule IDs are synthetic.

## Browser recovery notes

Direct Chrome was requested. Use its browser skill and fresh tab inventory after reconnecting. Close only owned stalled duplicates. CodeMirror replacement worked using locator.press('Control+a'), locator.press('Backspace'), then fill; ControlOrMeta and uppercase CUA chords were unreliable. Read actual source back through Control+a / Control+c and clipboard for verification. Avoid giant single-line payloads; the entry uses 800-character adjacent string literals.

TinyFish Default profile prof_e7b7124ce25144da only recorded google.com at the last profile check. Kaggle sign-in remains unconfirmed. Do not promise unattended authenticated actions work until verified. No background scheduling should be restored without a new user request.

## Latest confirmed launch — 24 November 2026

E007 **Version 2 / script373423352** was accepted via Save & Run All and is **QUEUED** for GPU T4 x2. Confirmed private in the viewer. Exact run: https://www.kaggle.com/code/shubhidixit06/casmi-e007-leader-preserving-tail-fusion?scriptVersionId=373423352 . This supersedes the earlier capacity-blocked status. Do not launch duplicates. There are no execution logs or completed outputs yet at this checkpoint. NTL jobs were not stopped. Scheduled checks remain disabled. Next inspect this exact run's status/logs, address any error, then validate e007_inference_status.json and tail invariants before authorized competition submission. No E007 official submission or score is claimed.

## Submitted — 24 November 2026 evening IST

Private E007 V2/script373423352 completed successfully in 11995.7 seconds (~3h20m). Verified 400 molecules, 25 candidates per row, official RDKit 2026.03.3, zero duplicate identities, zero tail-overlay first-guess changes and zero candidate-set changes. Full inference receipt is in experiments/e007/results/v2_inference_receipt.json. Final CSV SHA256: 3fbaa8e8d0e44c945e2506ea5d2a6e106d0c10f6acb85f4cb38cce7a490cf9bb.

Submitted this exact Version 2 and submission.csv to Enveda CASMI26 through the notebook submission dialog. Kaggle navigated to https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/submissions and confirmed a new top row: **CASMI E007 Leader Preserving Tail Fusion - Version 2**, status **Notebook Running** (21 seconds elapsed at observation). This is the official hidden scoring rerun, not the completed visible rehearsal. No official score yet. Do not submit again; check this existing submission on the next continuation. Notebook remains private; scheduled checks remain disabled. The submission description was left blank after the optional-description browser action stalled; acceptance was confirmed on the competition submissions page.
