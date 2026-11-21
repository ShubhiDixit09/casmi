# CASMI E003 offline evaluation

E002 reference code chooses the best cosine match from any scan. E003 requires two distinct query views to corroborate a structure and can only insert it at rank 2.

Requires Python, numpy, pandas, parquet support and scoring RDKit 2026.03.3. The CPU evaluator uses weighted entropy with greedy one-to-one peak alignment, an independent implementation. It does not claim numerical parity with Flash Entropy Search. The first implementation reads the GNPS rebuild where explicit adduct metadata is available. The E002 MassBank overlay synthesizes precursor m/z from neutral mass and polarity, which does not prove adduct identity. Use a documented MassBank mapping before adding those records.

Prepare a query parquet from a labeled validation panel. Supply a view column based on acquisition or collision energy, with matching values across duplicate scans from the same acquisition or energy. Required query fields are molecule_id, precursor_mz, adduct, ms2_mzs and ms2_normalized_intensities. Supply the full E002 inference CSV from that panel and a labels CSV with molecule_id, smiles and split (dev or locked). Split by canonical connectivity and remove validation labels from train-dependent references and anchors before producing the baseline. Keep the locked labels sealed until thresholds are frozen. Pass --fold-safe only after verifying training and reference provenance. A hold decision consumes zero leaderboard submissions.

```sh
python e003.py --queries queries.parquet --view-column collision_energy_ev \
  --gnps /kaggle/input/datasets/taeyangg4/casmi26-extlib-gnps-full \
  --baseline e002_full_validation.csv --labels validation_labels.csv \
  --out e003_results
```

The development split sets thresholds. CASMI stores collision_energy_ev as a list. The evaluator sorts and deduplicates the finite energy values to form a view identifier. CASMI train.parquet uses inchikey14 rather than molecule_id, so construct a query panel with explicit molecule IDs shared by both CSVs before running this command. The fast Kaggle commit and the hidden competition submission cannot supply E002 predictions for this labeled panel. The locked-panel report includes the candidate coverage ceiling and paired molecule-level metrics. If both methods clear the gate, the evaluator selects cosine to minimize inference changes. This is a validation tool. Integrating its selected rule into E002's hidden-test path and running a scored submission are subsequent steps contingent on validation.
