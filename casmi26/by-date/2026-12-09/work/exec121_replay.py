import ast
import csv
from statistics import fmean


def read_rankings(path):
    with path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    result = {row['molecule_id']: row['smiles'] for row in rows}
    if len(rows) != 150 or len(result) != 150:
        raise RuntimeError(f'Expected 150 distinct rows in {path}')
    return result


def audit_panel(source, benchmark, hold, aliases):
    counts = Counter()
    adduct_keys = defaultdict(set)
    polarity_keys = defaultdict(set)
    exact = {}
    for batch in source.iter_batches(columns=['ingest_lib', 'instrument_type', 'inchikey14',
                                              'adduct', 'normalized_smiles', 'ionization_mode']):
        keep = pc.and_(pc.equal(batch.column(0), 'enveda-np-examples'),
                       pc.is_in(batch.column(2), value_set=pa.array(sorted(benchmark))))
        for row in batch.filter(keep).to_pylist():
            if row['instrument_type'].lower() != 'timstof' or not row['normalized_smiles']:
                continue
            identity = row['inchikey14']
            counts[identity] += 1
            adduct = row['adduct']
            bucket = adduct if adduct in ('[M+H]+','[M-H]-','[M+Na]+','[M+NH4]+') else 'other'
            adduct_keys[bucket].add(identity)
            polarity_keys[str(row['ionization_mode']).lower()].add(identity)
            exact.setdefault(identity, set()).add(row['normalized_smiles'])
    overlap = {k for k, smiles in exact.items() if k in aliases or any(core.ik14(s) in hold for s in smiles)}
    n, spectra = len(counts), sum(counts.values())
    print(f"NP234_AUDIT|identities={n}|spectra={spectra}|median_spec={np.median(list(counts.values()))}"
          f"|mh_pos={len(adduct_keys['[M+H]+'])}|m_neg={len(adduct_keys['[M-H]-'])}"
          f"|na_pos={len(adduct_keys['[M+Na]+'])}|nh4_pos={len(adduct_keys['[M+NH4]+'])}"
          f"|other_adduct={len(adduct_keys['other'])}|in_val_split_v2={len(overlap)}"
          f"|outside_val_split_v2={n-len(overlap)}", flush=True)
    positive, negative = polarity_keys['positive'], polarity_keys['negative']
    print(f'NP234_POLARITY|positive_only={len(positive-negative)}|negative_only={len(negative-positive)}'
          f'|mixed={len(positive&negative)}|other_only={n-len(positive|negative)}',flush=True)
    if (n, spectra) != (234, 1097):
        raise RuntimeError('NP234 cohort diverged from the saved diagnostic')


def parity(cache, panel, test, merge, rule):
    state = cache/'k2_live_state'
    before = read_rankings(state/'submission_before_vt.csv')
    final = read_rankings(cache/'k2_submission.csv')
    vt = json.loads((state/'vt_lists.json').read_text())
    lib = pd.read_parquet(state/'frozen_candidate_evidence.parquet',
                          columns=['molecule_id','library_max']).groupby('molecule_id').library_max.max()
    pre = read_rankings(state/'submission_pre_apex_extlib.csv')
    uniq = state/'submission_pre_uniq.csv'
    compare = read_rankings(uniq) if uniq.exists() else before
    positive = test.assign(p=test.ionization_mode.astype(str).str.lower().str.startswith('pos')).groupby('molecule_id').p.all()
    stratum = {q for q in before if lib.get(q,0.)>=.825 or not positive.get(q,False)
               or pre[q].split(';')[0]!=compare[q].split(';')[0]}
    raw = {q:';'.join(merge(text.split(';')[:25],vt[q],rule)) if q in stratum and q in vt else text
           for q,text in before.items()}
    ids = list(panel.index)
    truth = {q:core.ik14(s) for q,s in panel.true_smiles.items()}
    def rr(q,text):
        keys = list(dict.fromkeys(k for s in text.split(';')[:25] if (k:=core.ik14(s))))
        return 1/(1+keys.index(truth[q])) if truth[q] in keys else 0.
    diff = [q for q in ids if raw[q] != final[q]]
    actual = fmean(rr(q,raw[q]) for q in ids)
    anchor = fmean(rr(q,final[q]) for q in ids)
    print(f'CELL35_PARITY|matched_rows={len(ids)-len(diff)}/{len(ids)}|exact_mrr={actual:.9f}'
          f'|saved_mrr={anchor:.9f}|diff={actual-anchor:+.9f}|row_diff={len(diff)}|ids={diff}',flush=True)
    if diff or list(raw)!=list(final) or abs(anchor-.668809)>=1e-6:
        raise RuntimeError('Cell 35 parity failed before indexing')
    return before, final, vt, stratum, rr


def post_index(panel, test, direct, gate, merge, rule, model, np_ids):
    before, final, vt, stratum, rr = gate
    ids = list(panel.index)
    specs = {q:prepare(g) for q,g in test.groupby('molecule_id',sort=False)}
    donor_peers = defaultdict(list)
    for q, ss in specs.items():
        for ad,p,m,it in ss:
            donor_peers[ad].append((p,q,m,it))
    def score(ss):
        candidates = paired_features(ss, near(ss,-1,-1))[12] if ss else pd.DataFrame()
        return dict(zip(candidates.ik14,model.predict(candidates[list(core.FEATS)]))) if len(candidates) else {}
    real, blind, rows = {}, {}, []
    for i,q in enumerate(ids,1):
        obs = specs.get(q,[])
        real[q] = score(obs)
        shuffled = blind_specs(q,obs,donor_peers)
        if shuffled:
            blind[q] = score(shuffled)
        bp = blind.get(q,{})
        for key in real[q].keys()|bp.keys():
            rows.append((q,key,real[q].get(key,np.nan),bp.get(key,np.nan),direct.get(q,np.nan)))
        if i%25==0:
            print(f'PREVT_ANALOG_PROGRESS|done={i}/150',flush=True)
    pd.DataFrame(rows,columns=['m76_id','canonical_key','pred_real','pred_blind','direct_sim']).to_parquet(
        WORK/'m76_analog_v7_preds.parquet',index=False)
    thresholds = (-2.5,-2.,-1.5,-1.,-.5,0.)
    def replay(q,preds,t,w):
        d = vt.get(q)
        if q not in stratum or not d or not direct.get(q,1.)<.80:
            return final[q]
        s = [v + (w*(1+max(-3.,min(3.,p))/3) if p is not None and p>=t else 0.)
             for v,k in zip(d['s'],d['keys']) for p in [preds.get(k)]]
        if s == d['s']:
            return final[q]
        order = sorted(range(len(s)),key=lambda i:-s[i])
        updated = dict(d,smiles=[d['smiles'][i] for i in order],keys=[d['keys'][i] for i in order],
                       s=[s[i] for i in order])
        return ';'.join(merge(before[q].split(';')[:25],updated,rule))
    def run(t,w):
        out = {q:replay(q,real[q],t,w) for q in ids}
        for cohort, queries in (('ALL150',ids),('NP123',np_ids)):
            vals=np.asarray([rr(q,out[q]) for q in queries])
            delta=vals-np.asarray([rr(q,final[q]) for q in queries])
            draw=np.random.default_rng(121).integers(len(queries),size=(1000,len(queries)))
            lo,hi=np.quantile(delta[draw].mean(1),[.025,.975])
            pairs=[q for q in queries if q in blind]
            blind_delta=fmean(rr(q,replay(q,blind[q],t,w))-rr(q,final[q]) for q in pairs) if pairs else float('nan')
            flips=sum(core.ik14(out[q].split(';')[0])!=core.ik14(final[q].split(';')[0]) for q in queries)
            insertions=sum(len(set(out[q].split(';'))-set(final[q].split(';'))) for q in queries)
            print(f'PREVT_ANALOG|{cohort}|tau={t:g}|w={w:g}|mrr={vals.mean():.9f}|recall={(vals>0).mean():.9f}'
                  f'|delta={delta.mean():+.9f}|ci={lo:+.9f},{hi:+.9f}|rescues={sum(delta>0)}|damages={sum(delta<0)}'
                  f'|rank1_flips={flips}|new_top25_insertions={insertions}|blind_gain={blind_delta:+.9f}|blind_n={len(pairs)}',flush=True)
        return fmean(rr(q,out[q]) for q in ids)
    best=max(thresholds,key=lambda t:run(t,.50))
    run(best,.25)
