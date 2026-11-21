# CASMI references

## Competition

- [Overview and evaluation](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview)
- [Rules, external data and code constraints](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules)
- [Official metric notebook](https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank)
- [Public notebook catalog](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/code)
- [Official de novo tutorial](https://www.kaggle.com/code/inversion/casmi-denovo-tutorial-notebook)

## Public baselines

- [Heliosli public demo](https://www.kaggle.com/code/heliosli/casmi26-0-496-public-demo). Highest visible score in the initial public-code sort, 0.496 on V1. The newer V3 carried different inputs.
- [Flexonafft Anchored Spectral Network](https://www.kaggle.com/code/flexonafft/casmi26-anchored-spectral-network). E002 source. Earlier broad library additions and rerankers regressed. Its latest fork uses the Taeyang pipeline.
- [Alex Chilton's 60-arm ledger](https://www.kaggle.com/code/alexchilton/casmi26-0-495-what-moved-the-board-60-arms). Four of 60 controlled changes gained >0.002, 34 fell, and the best isolated gain was +0.006. Its successive base, tail and network results moved 0.487 → 0.488 → 0.490 → 0.494 → 0.495. It also reports no gain from two tested library additions.
- [Taeyang 0.495 Network + FR + P5 Tail](https://www.kaggle.com/code/taeyangg4/casmi26-lb-0-495-network-fr-p5-tail). Train-anchored D-L1 propagation, measured-library overlay, learned fragment reranking and candidate generation in the lower ranks.
- Other notebooks surfaced in the score sort included Evidence-gated reranking, Enveda CASMI26 Starter Notebook, Dual-Neural & Physical Isomer, Network + 10/20 Train Anchors, and several Apex forks. Their listing scores were observed, without independent reproductions.

## Research and datasets

- [Flash entropy search](https://doi.org/10.1038/s41592-023-02012-9) and [implementation](https://github.com/YuanyueLi/FlashEntropySearch). Precursor-constrained measured-spectrum identity search. The E003 implementation uses an independent weighted-entropy peak alignment and does not claim numerical parity.
- [DreaMS](https://doi.org/10.1038/s41587-025-02663-3). Learned spectral embeddings show promise for retrieval within a precursor window. Deferred pending a measured gap and checkpoint/provenance audit.
- [GNPS rebuild](https://www.kaggle.com/datasets/taeyangg4/casmi26-extlib-gnps-full). Explicit adducts and source identifiers, 198,581 spectra across 147,414 structures. The compilation reports CC BY-NC-SA 4.0 with per-source terms.
- [Harmonized MassBank](https://www.kaggle.com/datasets/samartalwar/casmi-2026-spectral-library-massbankharmonized) and [MassBank resource paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12807615/). The E002 overlay uses the attachment, but its computed precursor is not proof of adduct. E003 pilots use GNPS only.
- [MSnLib](https://doi.org/10.1038/s41592-025-02813-0), [data release](https://zenodo.org/records/11163380), and [Spectraverse](https://pmc.ncbi.nlm.nih.gov/articles/PMC12903054/). Potential coverage extensions. Both overlap with existing libraries. Measure unique usable structure/adduct combinations and deduplicate by provenance before expanding.

## Other public code surfaced during sorting

- [Evidence-gated reranking](https://www.kaggle.com/code/kozykappa/enveda-casmi-2026-evidence-gated-reranking) and [CASMI26 Starter Notebook](https://www.kaggle.com/code/pablodiegoo/enveda-casmi26-starter-notebook)
- [Dual-Neural and Physical Isomer](https://www.kaggle.com/code/ozertuu/0-492-casmi26-dual-neural-physical-isomer) and [Spectra to Structures Deep EDA](https://www.kaggle.com/code/evgendvorkin/spectra-to-structures-deep-eda-molecular-clues)
- [Network + 10 Train Anchors](https://www.kaggle.com/code/mathleteutd/casmi26-0-495-network-10-train-anchors) and [Network + 20 Train Anchors](https://www.kaggle.com/code/mathleteutd/casmi26-0-495-network-20-train-anchors)
- [Sachidanand's Casmi26](https://www.kaggle.com/code/sachchidanandadaki/casmi26), [CASMI Fox Analog Propagation](https://www.kaggle.com/code/prvsiyan/casmi-fox-analog-propagation) and [CPU spectral-library baseline](https://www.kaggle.com/code/w2261501099/casmi-2026-cpu-spectral-library-baseline)
- [Enveda CASMI 0495 Fork](https://www.kaggle.com/code/chyibo/enveda-casmi-0495-fork), [Apex Sovereign Gold V8](https://www.kaggle.com/code/mohitnehete2005/casmi26-apex-500-sota-sovereign-gold-v8) and [APEX v80 reproduction](https://www.kaggle.com/code/gedouluhui/casmi26-0-495-apex-v80-repro)

These are discovery links from the public listing. They are retained as research leads.
