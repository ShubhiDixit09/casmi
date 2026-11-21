"""E005 cached shortlist evaluator. Never creates a Kaggle submission.

Cache JSONL contains one record per independent molecule:
molecule_id, connectivity, split (fit/dev/locked), truth_key,
ordered_keys, protected (bool), eligible_ranks (subset of 2..5),
features (one fixed-width numeric array for each rank 2..5).
Keys must come from the official RDKit 2026.03.3 metric upstream.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def reciprocal(row, order):
    return next((1 / rank for rank, key in enumerate(order[:25], 1)
                 if key == row['truth_key']), 0.0)


def validate(rows):
    owners = {}
    ids = set()
    for row in rows:
        if row['molecule_id'] in ids:
            raise ValueError('Repeated molecule ID')
        ids.add(row['molecule_id'])
        key = row['connectivity']
        if key in owners and owners[key] != row['split']:
            raise ValueError('Connectivity crosses splits')
        owners[key] = row['split']
        order = row['ordered_keys']
        if not 1 <= len(order) <= 25 or len(set(order)) != len(order):
            raise ValueError('Invalid canonical ranked list')
        if row['split'] not in ('fit', 'dev', 'locked'):
            raise ValueError('Unknown split')
        if any(rank not in range(2, min(5, len(order)) + 1)
               for rank in row['eligible_ranks']):
            raise ValueError('Invalid challenger rank')


def eligible(row):
    return [] if row['protected'] else sorted(set(row['eligible_ranks']))


def apply(row, model, threshold):
    order = row['ordered_keys'].copy()
    ranks = eligible(row)
    if not ranks:
        return order
    scores = model.predict_proba([row['features'][str(r)] for r in ranks])[:, 1]
    # ranks are ascending, so argmax preserves original rank on a tie.
    index = int(np.argmax(scores))
    if scores[index] >= threshold:
        rank = ranks[index] - 1
        order[0], order[rank] = order[rank], order[0]
    return order


def report(rows, model, threshold, bootstrap=False):
    before = np.array([reciprocal(r, r['ordered_keys']) for r in rows])
    orders = [apply(r, model, threshold) for r in rows]
    after = np.array([reciprocal(r, o) for r, o in zip(rows, orders)])
    delta = after - before
    changed = [r['molecule_id'] for r, o in zip(rows, orders) if o != r['ordered_keys']]
    result = dict(n=len(rows), baseline=float(before.mean()), treatment=float(after.mean()),
                  delta=float(delta.mean()), changed=len(changed),
                  wins=int((delta > 0).sum()), losses=int((delta < 0).sum()),
                  ties=int((delta == 0).sum()), top1_before=float((before == 1).mean()),
                  top1_after=float((after == 1).mean()), top25=float((before > 0).mean()),
                  affected=[dict(molecule_id=r['molecule_id'], before=float(b), after=float(a))
                            for r, b, a in zip(rows, before, after) if r['molecule_id'] in changed])
    if bootstrap:
        rng = np.random.default_rng(20261121)
        samples = [rng.choice(delta, len(delta), replace=True).mean() for _ in range(10000)]
        result['ci95'] = np.quantile(samples, [.025, .975]).tolist()
    return result


def run(rows, manifest, out):
    validate(rows)
    required = ('representative', 'reference_exclusions_verified', 'training_exclusions_verified',
                'final_writer_verified', 'p5_executed', 'disabled_parity_verified')
    if manifest.get('rdkit') != '2026.03.3' or not all(manifest.get(k) is True for k in required):
        raise ValueError('Cache provenance is insufficient for the requested evaluation')
    parts = {s: [r for r in rows if r['split'] == s] for s in ('fit', 'dev', 'locked')}
    if not all(parts.values()):
        raise ValueError('All three independent splits are required')
    gap = max(0, .500 - float(manifest['personal_control']))
    ceiling = np.mean([max([1 - 1 / rank for rank in eligible(r)
                           if r['ordered_keys'][rank - 1] == r['truth_key']] or [0])
                       for r in parts['dev']])
    result = dict(development_opportunity_ceiling=float(ceiling), target_gap=gap, decision='HOLD')
    if ceiling <= gap:
        return result
    x, y, weights = [], [], []
    for row in parts['fit']:
        leader_true = row['ordered_keys'][0] == row['truth_key']
        ranks = [rank for rank in eligible(row)
                 if leader_true != (row['ordered_keys'][rank - 1] == row['truth_key'])]
        for rank in ranks:
            x.append(row['features'][str(rank)])
            y.append(int(row['ordered_keys'][rank - 1] == row['truth_key']))
            weights.append(1 / len(ranks))
    if len(set(y)) != 2:
        result['reason'] = 'Insufficient fit pairs or only one preference class'
        return result
    model = make_pipeline(SimpleImputer(add_indicator=True, keep_empty_features=True),
                          StandardScaler(), LogisticRegression(C=1, max_iter=2000, random_state=0))
    model.fit(x, y, logisticregression__sample_weight=weights)
    trials = [(t, report(parts['dev'], model, t)) for t in (.70, .80, .90)]
    threshold, development = max(trials, key=lambda t: (t[1]['delta'], -t[1]['changed'], t[0]))
    # Persist the frozen decision BEFORE evaluating locked outcomes.
    out.mkdir(parents=True, exist_ok=True)
    (out / 'frozen_rule.json').write_text(json.dumps(dict(threshold=threshold,
        feature_names=manifest['feature_names'], development=development), indent=2))
    locked = report(parts['locked'], model, threshold, bootstrap=True)
    result.update(threshold=threshold, development=development, locked=locked)
    if locked['changed'] and locked['delta'] > gap and locked['ci95'][0] > 0:
        result['decision'] = 'STATISTICAL_GATE_PASSED_PENDING_RUNTIME_AND_LEAKAGE_INSPECTION'
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.cache).read_text().splitlines() if line.strip()]
    result = run(rows, json.loads(Path(args.manifest).read_text()), Path(args.out))
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / 'evaluation.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
