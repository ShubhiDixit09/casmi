def npf_family(value):
    if value is None:
        return None
    if not isinstance(value, str):
        try:
            value = next(iter(value), None)
        except TypeError:
            value = str(value)
    if value is None:
        return None
    value = re.split(r"[|;,]", str(value).strip("[]'\" "))[0].strip(" '\"")
    return value if value and value.lower() not in ("nan", "none", "unknown") else None


def ex_sets_from_labels(labels, natural, lotus, version):
    e180 = set(labels.loc[labels.ingest_lib.eq("enveda-180"), "inchikey14"])
    other = labels.loc[~labels.ingest_lib.isin(("enveda-180", "enveda-np-examples"))].dropna()
    other_keys = set(other.inchikey14)
    if version == "1.0":
        return e180 - natural, (other_keys - e180) - natural
    counts = other.groupby("inchikey14").ingest_lib.nunique()
    common = set(counts.index[counts.ge(2)])
    solo = set(counts.index[counts.eq(1)])
    screening = set(other.loc[other.ingest_lib.isin(("pluskal_ms2", "drug_plus")), "inchikey14"])
    natural = natural | lotus
    tier_a = (screening & solo) - natural - common
    return tier_a, (other_keys - e180) - natural - common - tier_a


def rr(truth, ranks):
    return 1 / (ranks.index(truth) + 1) if truth in ranks else 0.


def panel_audit():
    source = "casmi26-natural-product-panel-benchmark"
    ranked = pd.read_parquet(asset("main_candidates.parquet", source))
    panel = pd.read_parquet(asset("panel.parquet", source), columns=["molecule"])
    truths = sorted(panel.molecule.unique())
    assert len(truths) == 250, f"Expected 250 benchmark identities, got {len(truths)}"
    print(f"Panel vs current train NP examples: {len(set(truths) & set(groups))}/250 exact identity overlaps", flush=True)
    natural_file = asset("natural_products.parquet", "casmi26-natural-product-knowledge-table")
    fields = pq.read_schema(natural_file).names
    nat = pd.read_parquet(natural_file, columns=[k for k in ("ik14", "scorer_key", "np_pathway") if k in fields])
    nat["family"] = nat.np_pathway.map(npf_family)
    fam = nat.dropna(subset=["ik14", "family"]).drop_duplicates("ik14").set_index("ik14").family
    background = fam.loc[~fam.index.isin(truths)].value_counts(normalize=True)
    background = background[background.ge(.005)]
    background /= background.sum()
    fold_rows = np.array_split(np.random.default_rng(20261126).permutation(truths), 5)
    fold_holdings = {}
    for fold, held in enumerate(fold_rows):
        train = set(truths) - set(held)
        counts = fam.reindex(sorted(train)).dropna().value_counts().reindex(background.index, fill_value=0)
        ratios = (counts + 20 * background) / (counts.sum() + 20) / background
        log_ratios = np.log(ratios).clip(-2, 2).to_dict()
        fold_holdings.update({key: (fold, log_ratios) for key in held})
    nat_keys = set().union(*(set(nat[k].dropna()) for k in ("ik14", "scorer_key") if k in nat))
    pool_hits = list(ROOT.rglob("pool_meta.parquet"))
    if pool_hits:
        pool = pd.read_parquet(sorted(pool_hits)[0], columns=["key", "src"])
        nat_keys.update(pool.loc[pool.src.ge(2), "key"].dropna())
    lotus_path = asset("candidates_lotus.parquet", "casmi26-lotus-candidates")
    lotus_fields = pq.read_schema(lotus_path).names
    lotus_key = next(k for k in ("inchikey14", "ik14", "inchikey") if k in lotus_fields)
    lotus = set(pd.read_parquet(lotus_path, columns=[lotus_key])[lotus_key].dropna().astype(str).str[:14])
    ea = [ex_sets_from_labels(train_index, nat_keys, lotus, version) for version in ("1.0", "1.1")]
    results = []
    for scenario, sf in ranked.loc[ranked["rank"].le(25)].groupby("scenario"):
        candidates = {key: list(dict.fromkeys(g.sort_values("rank").candidate_key.dropna()))
                      for key, g in sf.groupby("molecule")}
        for truth in truths:
            ranks = candidates.get(truth, [])
            fold, ratios = fold_holdings[truth]
            values = [ratios.get(fam.get(key), 0.) for key in ranks]
            rec = dict(scenario=scenario, fold=fold, known=sum(fam.get(k) in ratios for k in ranks), slots=len(ranks))
            for lam in (0., .20, .35, .50):
                ordered = ranks[:1] + [ranks[i] for i in sorted(range(1, len(ranks)),
                           key=lambda i: 1.5 * math.log(i + 1) - lam * values[i])]
                rec[f"NPF {lam:.2f}"] = rr(truth, ordered)
            for label, (a, b) in zip(("E180X 1.0", "E180X 1.1"), ea):
                if ranks and ranks[0] not in a:
                    out = ranks[:1] + sorted(ranks[1:], key=lambda k: 2 if k in a else int(k in b))
                else:
                    out = sorted(ranks, key=lambda k: 2 if k in a else int(k in b))
                rec[label] = rr(truth, out)
            results.append(rec)
    frame = pd.DataFrame(results)
    metrics = [c for c in frame if c.startswith(("NPF", "E180X"))]
    summary = frame.groupby("scenario")[metrics].mean()
    summary["n"] = frame.groupby("scenario").size()
    summary["known_family_slots"] = (frame.groupby("scenario").known.sum() /
                                     frame.groupby("scenario").slots.sum())
    print("Probe 1 | 5-fold cross-fitted known-family NPF and E180X MRR@25\n" + summary.round(6).to_string(), flush=True)
    print(f"Probe 1 folds={[len(f) for f in fold_rows]}, known truth families={sum(k in fam.index for k in truths)}, LOTUS identities={len(lotus)}", flush=True)


panel_audit()
