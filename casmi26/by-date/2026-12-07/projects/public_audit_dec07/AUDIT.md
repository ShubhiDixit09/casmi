# Dec 7 public-source audit

All three pulled sources declare the same 23 datasets, one v80 notebook and no Kaggle model sources. Readable notebook source and listed slugs are not verification of public availability for every attachment or of upstream training provenance. Specifically flag ahmedberatozer ICEBERG/GLACIER, Saner and the five jnliang model bundles for provenance against K2. Cell 31 embeds analog_core.py, analog_fpnet.py, analog_gen.py, frag_rescore.py and analog_ranker3.txt; Cell 32 warms the ranker from that exported model rather than fitting it. The three sources have identical Cells 31–35 (asset extraction, N12, VT replay, agreement, and snapshot).

| Source | Score attribution | Verified changes |
| --- | --- | --- |
| banany338/casmi26-v66ag-explained-public-inputs-only | Documentation reports v20 0.524 and v23 0.527, current source includes V24 | Current Cell 38 prefers a six-scorer fused pre-overlay snapshot for weak positives, falling back to the plain checkpoint. |
| banany338/casmi26-0-522-explained-ice-gl-rank-1-lock | Documentation reports v21 0.526, current source includes V23 | Current Cell 36 changes positive weights to 0.20/0.20/0.26/0.12/0.12/0.10. These weights are not a verified 0.526 result. |
| kozykappa/casmi26-lb-0-527-6-scorer-fusion-analog-n12 | 0.527 claimed in source/title | N12 raises analogue neighbours from 8 to 12. Cell 36 KEEP1 same-formula fusion with H1N1 positive proxy. Positive weights ICEBERG/GLACIER/V10/V9/crossphys/V11 = 0.25/0.25/0.22/0.10/0.10/0.08. V11 uses 0.60 validation/0.40 final when both exist. |

All three use a VT agreement bonus of 0.5*(1+clip(pred,-3,3)/3), with prediction >= -1, existing VT candidate and direct similarity <0.80. The STRAT weak group requires all-positive spectra, library maximum <0.825 and no ExtLib rank-1 change. It rolls back to a snapshot on those rows. The code references pre-UNIQ state; a new batch-uniqueness change relative to K2 was not verified.

For clean-room CV, isolate KEEP1 and the N8/N12 retrieval change with approved weights and a leak-free analogue index. Do not promote the leaderboard-derived weak stratum, 132-row tuning, or the embedded ranker based on these scores. Public-source visibility is not a provenance verdict.
