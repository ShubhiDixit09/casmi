# Experiment and submission ledger

Last verified 2026-11-21, IST. The original authors' public scores are recorded separately from the scores on this account.

| Experiment | Source and version | Our Kaggle record | Result |
|---|---|---|---|
| E001 | [Heliosli V1, 368643985](https://www.kaggle.com/code/heliosli/casmi26-0-496-public-demo?scriptVersionId=368643985), upstream 0.496. Its scored version had private inputs. Forked [V3, 371488959](https://www.kaggle.com/code/heliosli/casmi26-0-496-public-demo?scriptVersionId=371488959). | [Saved V1, 372067152](https://www.kaggle.com/code/shubhidixit06/casmi-e001-heliosli-public-baseline?scriptVersionId=372067152) | Kaggle blocked submission due to six non-versioned attachments. The queued notebook run was cancelled at 0 seconds. No submission. |
| E002 | [Flexonafft Anchored Spectral Network V20, 371434426](https://www.kaggle.com/code/flexonafft/casmi26-anchored-spectral-network?scriptVersionId=371434426), upstream 0.495 | [Submitted V1, 372067903](https://www.kaggle.com/code/shubhidixit06/casmi-e002-anchored-spectral-baseline?scriptVersionId=372067903) | Notebook commit succeeded. Hidden scoring was still running at last verification. This is the only confirmed leaderboard submission. |
| E003 | Rank-2 rescue using independent spectra that agree on one candidate. | [Private diagnostics](https://www.kaggle.com/code/shubhidixit06/casmi-e003-coverage-diagnostic) | Offline evaluator and real-data screens. The 512-structure cosine pilot yielded zero proposals. No leaderboard submission or measured MRR delta. |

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
| [V5, 372083119](https://www.kaggle.com/code/shubhidixit06/casmi-e003-coverage-diagnostic/log?scriptVersionId=372083119) | 128-structure funnel with per-scan counters at precursor, four-fragment and cosine stages. Tests agreement at ≥0.75, margin ≥0.03. | Launched and reached matching. Final output not yet verified in this archive. |

GNPS dataset version ID 21911692 was attached to the diagnostics. Its peak weights are stored as square roots of relative intensity. The offline evaluator reconstructs intensities before applying its scoring transforms.

The offline evaluator passed synthetic checks for duplicate scans, agreement, rank-2 insertion, coverage ceiling and hold behavior. A leakage-audited, labeled holdout with full E002 inference and matched evaluation rows is still required for a paired MRR estimate. The proposed submission rule is ≥+0.002 MRR@25, gains on multiple molecules, and a positive lower paired 95% bootstrap bound. The pilot has not cleared that gate.
