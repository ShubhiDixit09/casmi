# CASMI26 public 0.52 source audit

## Coverage and evidence

I pulled complete source and published attachment metadata for 27 public notebooks. Discovery combined the top 35 score-sorted competition results with 0.520, 0-520, 0520, 0.521, 0.522 and 0.52 searches. Search sometimes matches the body rather than the score. Kaggle's listing API returned ranking order without numeric score fields. The browser score page was unavailable in this session. This report distinguishes score/title claims, source behavior and actual measured CV. It cannot establish an exhaustive numeric 0.520+ census or bind a displayed score to the latest source version.

The comparison covers all outer executable cells, normalized code sequences, literal subprocess source and the visible embedded payload formats. Nineteen notebooks contain the same 21 losslessly compressed upstream cells; all 399 copies were decoded and verified against their embedded hashes. The same 19 also contain identical byte-for-byte analog source, runner and ranker artifacts. Attachments were compared to Sub K0. External binaries and training provenance are unverified unless independently pinned. No notebooks were executed.

## Findings and decision

### 1. The two main 0.520 groups share a base. NLC is the executable delta.

- **Overlay + ICE/GL** — Kozykappa v6, Alex Chilton's “78 Arms” v15, Jacob Cascone, Qianshichao pub0520b and Xuchentao's longer name are 36/36 normalized executable-cell matches. The Xuchentao and Jacob titles mention NLC, but their fetched executable sequence is the group without the standalone NLC cell. Alex's analysis is useful context, but its notebook is the same executable experiment.
- **NLC + overlay + ICE/GL** — Kozykappa v1, Xuchentao 0520-nlc, Qianshichao pub0520, exp393, exp396 and exp397 are 37/37 normalized executable-cell matches. Titles describe ICE/GL, NPX 0.38 or NPF/APrior experiments, but there is no corresponding executable-cell delta within this group. Attachment differences still matter. Exp393/396/397 add the unverified ahmedberatozer ICE and GL datasets relative to K0.
- **Exact incremental operation** — standalone NLC cell 32 runs after the analog candidate dump and before VT, agreement replay, formula overlay and final ICE/GL. It uses weight 1.0 and Rank 1 locked, shields direct-library similarity at 0.90, caps group size at 12 and runtime at 900 s. Candidate cues come from sugar and acyl neutral losses and diagnostic fragment support. Later stages still may change Rank 1.
- **Formula overlay** — top-10 votes weighted by inverse square root of rank. The active score is `-log(rank)+1.35*(0.75*mass_fit+0.50*formula_vote+1.10*documentation)`, where mass fit is Gaussian with a 5 ppm scale. Documentation weights are 0.46 citation, 0.31 LOTUS/origin, 0.13 substance, 0.10 source breadth. A challenger originally below rank 4 cannot take Rank 1. The current offline Formula/NLC v3 gain is therefore evidence for the combined prior, and the no-LOTUS ablation is the relevant discriminator.
- **Physics** — final same-formula ICE/GL group rerank after overlay, using a reciprocal-rank prior, equal 0.50/0.50 weights and a minimum-coverage gate of two. H1N1 uses genuine protonated spectra when available and builds a protonated proxy for eligible ammonium/dehydrated observations. The wrapper's presence does not verify the external weights or establish marginal gain. Stock H1N1 already failed our paired CV gate.

### 2. Analog provenance is the shared blocker, including forks with clean-looking mount lists

The 19 embedded copies carry these identical files: `analog_core.py`, `analog_fpnet.py`, `analog_gen.py`, `frag_rescore.py`, and `analog_ranker3.txt`. The ranker hash is `83ee5eab12497add3d8c1e31761c5a2c5d704729331f32d5f171bcaf6ce87ee0`. The notebook reconstructs these files from literals even when no analog dataset appears in the metadata. This verifies byte identity and supplies executable retrieval code. Training split, FPNet feature provenance and holdout exclusion for the bundled fit remain unverified.

The retrieval package uses same-adduct modified cosine, 30 peaks, up to six scans, eight neighbors, a ±0.012 Da shifted-precursor window, minimum cosine 0.50 and four matched fragments. Candidates come from mass-consistent one- or two-step edits. Agreement only boosts VT candidates also present in the analog list, with direct similarity below 0.80 and prediction at least -1. The boost is `0.5*(1+clip(p,-3,3)/3)`. Replay checks whether the unchanged VT ordering reproduces the incoming list before adopting a change. The clean 15-feature refit can test the mechanism without the four FPNet-derived features or the public fitted artifact. **Verdict: extract mechanism only.**

### 3. Genuine incremental changes worth distinguishing

| Notebook | Executable change and gate | Audit decision |
|---|---|---|
| Torrreeesss Forward-Aware Consensus | Adds cell 36 after final ICE/GL. Adjacent swaps within ranks 2–25, up to 3 passes and 3 positions of movement. Needs ≥3 covered candidates and agreement from both neural models. Gain combines the original negative log-rank difference, 0.20 neural delta and 0.20 clipped analog delta, threshold >0.015. Protects pairwise ICE/GL promotions and shields direct ≥0.80 or library ≥0.90. Can operate without analog support. | Highest-priority new mechanism. First test neural-only on verified per-candidate scores, with contamination checks on the exported neural tables. Rank 1 and candidate membership stay fixed. |
| Aditya exp394 SDR | Adds final cell 37 with a dual-neural tail reordering. `SDR_LAM=0.10`, `SDR_BLEND=0.25`, ranks 2–25, ≥3 covered, max movement 3. | Isolate as comparator to FACS. Adds unverified physics mounts and inherits embedded ranker. |
| Shalu exp395 r1lock | Replaces final physics cell. Keeps the incoming first candidate and applies physics order to the remaining tail. | Useful damage-control ablation, distinct from unlocking Rank 1. No new physics evidence. |
| Aditya exp398 top35 | Replaces final physics cell. Builds and reranks up to 35 candidates from the incoming string. | Measure actual rows with >25 candidates first. This cell cannot expand an already truncated list. |
| Banany explained-public v8 | Extends the NLC branch with insertion stages and final analog slots 3/5/7, direct gate 0.80; leader preserved for final insertion. Optional ICE/GL multiplier 1.0 is inactive. | Use clean analog predictions for insertion CV. Public-input label does not validate fitted weights. |
| Dennis parent-spectrum v11 | V66AG plus selected VT tail restore at threshold 4.0. Other variants defined in the cell do not establish execution. | Separate tail-restore ablation only. Embedded ranker remains. |
| Mizerolucky V66AG v8 | Stops after analog agreement and final output validations. No formula/ICE+GL tail of the Kozykappa overlay branch. | Useful provenance reference for the embedded V66AG route. |
| Koushik 0.519 overlay | 35/36 normalized matches to Kozykappa no-NLC, plus an inserted cell and changed final physics cell; adds ahmedberatozer ICE/GL mounts. | Comparison branch, no rebase. |
| Özer v152 and Ccuuuuy v1 | 35/35 normalized executable-cell matches despite 0.517+ vs 0.520 titles. Adds explicit Özer analog and ahmedberatozer physics mounts relative to K0. | One source family. Provenance flag. |
| Sujan APEX v2 | 31 executable cells shared with original v66ag. Adds a live NLC/reranking stack, analog dump of up to 200 per molecule with FPNet on, agreement weight 0.5, shortlist overlay and H1N1. Final verification is audit-only. | No clean rebase. Attached analog ranker and physics lineage unverified. |
| Gengsr CE-fix and Dfenglei p520 | 34/34 normalized executable-cell matches. Sovereign post-VT formula posterior hedge, Apex reranking and class-3 single-step generation. CE parser takes median finite normalized CE, falls back to numeric instrument text. | Candidate CE parsing mechanism can be isolated. Added V4b, LOTUS and quantum cache lack a verified clean provenance here. |
| Aditya exp338 Sovereign | 33/34 normalized matches to the CE-fix branch. Same formula/Apex/de novo stages and added assets. | Same mixed-provenance family. No clean rebase. |
| Jtheyogi linked analogues 0523 | Linked-neighbor analog proposal stage, different from standalone V66AG agreement. Adds `nakhun/casmi26-extlib2`, `takumuhata/casmi26-extlib`, `ahmedberatozer/casmi26-v3-models` and `godgod3/casmi26-scorer-train-v80-1` relative to K0. 0523 is a title claim. | Flag and do not rebase. |
| José original V66AG v1 | Upstream analog dump and VT agreement replay. Its blank metadata attachment entry leaves part of provenance unresolved. | Reference for exact replay behavior only. |

## Next CV decisions

1. Treat the two 0.520 groups as one base and one NLC ablation. The strongest comparable existing positive evidence is Formula/NLC v3, which moves 338-query MRR from 0.417097 to 0.529025 for the combined arm. The independent clean formula run passed preflight and zero canonical donor overlap, then exceeded its 240 s deadline. The no-LOTUS treatment effect remains unmeasured.
2. Use the running competition-only 15-feature model for agreement and insertion, recording recall separately from rank improvement. Do not promote until strict identity exclusion, blind and paired CI checks pass.
3. If testing a novel 0.520 derivative next, prioritize FACS neural-only versus SDR on the same fixed candidate lists. Compare MRR@25 and ranks 2–5, with matched-mass blind and paired molecule bootstrap. Add clean analog evidence as a separate arm. Keep K0 Cell 34 unchanged.
4. Keep official stock GLACIER and SimNP v3 as defaults. The peer scores are overall stack results, so they do not overturn our isolated H1N1, GLACIER CF, or scorer promotion gates.

## Source and attachment inventory

The following notebook links identify the latest fetched source. Per-notebook added and removed attachments below are relative to Sub K0. `inventory.json` contains the full per-notebook source hashes and attachment lists. `embedded_artifacts.json` and `compressed_upstream_cells.json` record decoded payload hashes.

| Source | Version | Code cells | Added vs K0 | Removed vs K0 |
|---|---:|---:|---|---|
| [adityaraj0612/casmi26-exp338-sovereign-0520-denovo-vanguard](https://www.kaggle.com/code/adityaraj0612/casmi26-exp338-sovereign-0520-denovo-vanguard) | 1 | 34 | `ahmedberatozer/casmi26-v4b-models`, `ozertuu/quantum-sim-linalg-cache`, `qwertykeypadapple/casmi26-lotus-candidates` | `ishankarnick/casmi26-vtpid` |
| [adityaraj0612/casmi26-exp393-0520-v66ag-icegl](https://www.kaggle.com/code/adityaraj0612/casmi26-exp393-0520-v66ag-icegl) | 1 | 37 | `ahmedberatozer/casmi26-glacier`, `ahmedberatozer/casmi26-iceberg` | — |
| [adityaraj0612/casmi26-exp394-0520-v66ag-sdr](https://www.kaggle.com/code/adityaraj0612/casmi26-exp394-0520-v66ag-sdr) | 1 | 38 | `ahmedberatozer/casmi26-glacier`, `ahmedberatozer/casmi26-iceberg` | — |
| [adityaraj0612/casmi26-exp397-0520-v66ag-npf-aprior](https://www.kaggle.com/code/adityaraj0612/casmi26-exp397-0520-v66ag-npf-aprior) | 1 | 37 | `ahmedberatozer/casmi26-glacier`, `ahmedberatozer/casmi26-iceberg` | — |
| [adityaraj0612/casmi26-exp398-0520-v66ag-top35](https://www.kaggle.com/code/adityaraj0612/casmi26-exp398-0520-v66ag-top35) | 1 | 37 | `ahmedberatozer/casmi26-glacier`, `ahmedberatozer/casmi26-iceberg` | — |
| [alexchilton/casmi26-0-520-what-moved-the-board-78-arms](https://www.kaggle.com/code/alexchilton/casmi26-0-520-what-moved-the-board-78-arms) | 15 | 36 | — | — |
| [banany338/casmi26-v66ag-explained-public-inputs-only](https://www.kaggle.com/code/banany338/casmi26-v66ag-explained-public-inputs-only) | 8 | 42 | — | — |
| [ccuuuuy/casmi26-0-520-from-peaks-to-structures](https://www.kaggle.com/code/ccuuuuy/casmi26-0-520-from-peaks-to-structures) | 1 | 35 | `ahmedberatozer/casmi26-glacier`, `ahmedberatozer/casmi26-iceberg`, `ozertuu/casmi26-analog-channel` | — |
| [dennis6886/casmi26-parent-spectrum-reranking](https://www.kaggle.com/code/dennis6886/casmi26-parent-spectrum-reranking) | 11 | 36 | — | — |
| [dfenglei/casmi26-p520-fork](https://www.kaggle.com/code/dfenglei/casmi26-p520-fork) | 1 | 34 | `ahmedberatozer/casmi26-v4b-models`, `ozertuu/quantum-sim-linalg-cache`, `qwertykeypadapple/casmi26-lotus-candidates` | `ishankarnick/casmi26-vtpid` |
| [gengsr/casmi26-public-sovereign-0-520-route-with-ce-fix](https://www.kaggle.com/code/gengsr/casmi26-public-sovereign-0-520-route-with-ce-fix) | 1 | 34 | `ahmedberatozer/casmi26-v4b-models`, `ozertuu/quantum-sim-linalg-cache`, `qwertykeypadapple/casmi26-lotus-candidates` | `ishankarnick/casmi26-vtpid` |
| [jacobcascone/casmi26-auto-casmi260517nlcoverlayicegl](https://www.kaggle.com/code/jacobcascone/casmi26-auto-casmi260517nlcoverlayicegl) | 1 | 36 | — | — |
| [josepedrosolano/casmi26-v66ag](https://www.kaggle.com/code/josepedrosolano/casmi26-v66ag) | 1 | 33 | — | — |
| [jtheyogi/enveda-casmi26-apex-v2450-linked-analogues-0523](https://www.kaggle.com/code/jtheyogi/enveda-casmi26-apex-v2450-linked-analogues-0523) | 1 | 33 | `ahmedberatozer/casmi26-v3-models`, `godgod3/casmi26-scorer-train-v80-1`, `nakhun/casmi26-extlib2`, `takumuhata/casmi26-extlib` | `ishankarnick/casmi26-vtpid`, `popwenman/casmi26-scorer-train-v80` |
| [koushikrudra/lb-0-519-casmi-overlay-of-baseline](https://www.kaggle.com/code/koushikrudra/lb-0-519-casmi-overlay-of-baseline) | 1 | 37 | `ahmedberatozer/casmi26-glacier`, `ahmedberatozer/casmi26-iceberg` | — |
| [kozykappa/casmi26-lb-0-520-v66ag-nlc-overlay-ice-gl](https://www.kaggle.com/code/kozykappa/casmi26-lb-0-520-v66ag-nlc-overlay-ice-gl) | 1 | 37 | — | — |
| [kozykappa/casmi26-lb-0-520-v66ag-overlay-ice-gl](https://www.kaggle.com/code/kozykappa/casmi26-lb-0-520-v66ag-overlay-ice-gl) | 6 | 36 | — | — |
| [mizeroluckygall/casmi26-v66ag-analog-channel](https://www.kaggle.com/code/mizeroluckygall/casmi26-v66ag-analog-channel) | 8 | 35 | — | — |
| [ozertuu/casmi26-0-517-from-peaks-to-structures](https://www.kaggle.com/code/ozertuu/casmi26-0-517-from-peaks-to-structures) | 152 | 35 | `ahmedberatozer/casmi26-glacier`, `ahmedberatozer/casmi26-iceberg`, `ozertuu/casmi26-analog-channel` | — |
| [qianshichao/casmi26-pub0520](https://www.kaggle.com/code/qianshichao/casmi26-pub0520) | 1 | 37 | — | — |
| [qianshichao/casmi26-pub0520b](https://www.kaggle.com/code/qianshichao/casmi26-pub0520b) | 1 | 36 | — | — |
| [shalukumari456/casmi26-exp395-0520-v66ag-r1lock](https://www.kaggle.com/code/shalukumari456/casmi26-exp395-0520-v66ag-r1lock) | 1 | 37 | `ahmedberatozer/casmi26-glacier`, `ahmedberatozer/casmi26-iceberg` | — |
| [shalukumari456/casmi26-exp396-0520-v66ag-npx038](https://www.kaggle.com/code/shalukumari456/casmi26-exp396-0520-v66ag-npx038) | 1 | 37 | `ahmedberatozer/casmi26-glacier`, `ahmedberatozer/casmi26-iceberg` | — |
| [sujanmajhisuzan/casmi26-apex-v2-unified](https://www.kaggle.com/code/sujanmajhisuzan/casmi26-apex-v2-unified) | 1 | 37 | `ahmedberatozer/casmi26-glacier`, `ahmedberatozer/casmi26-iceberg`, `ozertuu/casmi26-analog-channel` | — |
| [torrreeesss/casmi26-0-520-baseline-forward-aware-consensus](https://www.kaggle.com/code/torrreeesss/casmi26-0-520-baseline-forward-aware-consensus) | 1 | 37 | — | — |
| [xuchentao/casmi26-0520-nlc](https://www.kaggle.com/code/xuchentao/casmi26-0520-nlc) | 1 | 37 | — | — |
| [xuchentao/casmi26-0520-v66ag-nlc-overlay-ice-gl](https://www.kaggle.com/code/xuchentao/casmi26-0520-v66ag-nlc-overlay-ice-gl) | 1 | 36 | — | — |
