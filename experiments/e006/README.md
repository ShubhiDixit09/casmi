# E006 leader challenger

Implementation in progress. Personal control is good boy V3/script373056331, public score 0.505.

## Completed

- Archived all 25 executable source cells from the scored control. Source cell hashes are in source_manifest.json. Markdown and historical output are excluded from the executable archive. Upstream authors remain credited in the archived code and original Kaggle notebook.
- capture.py uses RDKit 2026.03.3, validates exact ID coverage and retains actual candidate slot positions.
- evaluate.py trains a pairwise logistic challenger with equal molecule weights, retains the option to abstain, preserves relative order on promotion, freezes the model before locked scoring, and reports paired molecule and scaffold bootstrap intervals.
- localization.py scores shifted and unchanged peak support for supplied single-edit atom mappings, enforcing one-to-one peak matching. Generating chemically valid atom mappings and reference fragment assignments remains pending.
- inventory.py and cached_opportunity.py executed successfully in Kaggle's draft runtime. Public notebook https://www.kaggle.com/code/shubhidixit06/casmi-e006-validation-capture saved with Quick Save. This saves executed diagnostic results. It is not a successful full-pipeline commit or competition submission.

## Measured diagnostic

The older labelled_candidate_scores.parquet contains 3,000 rows for 120 molecules. Baseline MRR is 0.916299603174603, 105 truths rank first, seven second, three third, one fifth, one outside the candidate list. Three other ranks account for the remaining molecules. Eligible top-25 promotion ceiling with library_max >= 0.9 protection is 0.054811507936507936.

The panel_audit.json explicitly states public_pretraining_overlap UNKNOWN and full1 trained on competition data. The cache is from an older pipeline. These numbers cannot establish a gain against the final 0.505 control. The scorer v80 audit reports 273,833 identities and a random molecular holdout of 27,383 identities.

## Pending integration

1. Reconstruct the final 0.505 writer on independent query identities, with per-component model training exclusions and reference acquisition exclusions.
2. Export final rankings and aligned deeper candidates, prove disabled parity, and construct fit/dev/locked caches.
3. Supply reference atom mappings and fragment assignments to localization.py, including a shuffled-site comparator.
4. Fit and evaluate the competing variants, then qualify one full offline rehearsal and competition submission.

No challenger has been trained on a qualifying real cache. No official scoring slot was used for E006. A full-path validation result and a score improvement remain unverified.

Run local regression checks with `python -m unittest discover -s experiments/e006 -p test_regressions.py -v`.

## Continued execution on 24 November IST

Added replay.py to route the archived final writer to an explicit external query directory. The only source adaptations are competition-file routing in the outer notebook and two inner source cells. Hashes for the adapted source are regenerated and checked by the inherited runner. The adapter has a regression check that preserves unrelated scoring constants.

An external census found 114 structure keys outside the competition labels, and 62 keys (78 spectra) also outside the attached GNPS and MassBank metadata keys. After supported-adduct and peak-count filtering, an eight-molecule/nine-spectrum routing pilot was launched on dual T4 in the E006 draft. The second engine completed all eight molecules in 614 seconds, and the PubChem channel completed all eight. The main engine remains in progress at this checkpoint. Canonicalized cross-library identity and per-checkpoint pretraining audits remain unverified.

Added bounded single-edit atom mapping, reference fragment atom assignments, acquisition deduplication, precursor/adduct consistency, site scoring with per-molecule time budgets, a shuffled-atom ablation, final ranking cache assembly, and automatic pilot reports. These components are implemented. The end-to-end pilot and the new site-feature integration remain unverified until the running job finishes. Nine targeted local regression checks pass under RDKit 2026.03.3.
