"""Evaluate one leader promotion per molecule from audited final-writer caches."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def promote(order, key):
    return [key] + [candidate for candidate in order if candidate != key][:24]


def rr(row, order):
    return next((1 / rank for rank, key in enumerate(order[:25], 1)
                 if key == row['truth_key']), 0.0)


def choices(row):
    return [] if row['protected'] else row['challengers']


def validate(rows, features):
    ids, identities, scaffolds = set(), {}, {}
    for row in rows:
        if row['molecule_id'] in ids:
            raise ValueError('Repeated molecule ID')
        ids.add(row['molecule_id'])
        if row['split'] not in ('fit', 'dev', 'locked'):
            raise ValueError('Unknown split')
        if row['connectivity'] != row['truth_key']:
            raise ValueError('Truth and query identity disagree')
        for mapping, key in [(identities, row['connectivity']), (scaffolds, row['scaffold'])]:
            if key in mapping and mapping[key] != row['split']:
                raise ValueError('Identity or scaffold crosses splits')
            mapping[key] = row['split']
        order = row['ordered_keys']
        if not order or len(order) > 25 or len(set(order)) != len(order):
            raise ValueError('Invalid baseline order')
        seen = set()
        for candidate in row['challengers']:
            key = candidate['key']
            values = candidate['features']
            if key == order[0] or key in seen or len(values) != len(features):
                raise ValueError('Invalid challenger')
            if any(value is not None and not np.isfinite(value) for value in values):
                raise ValueError('Non-finite feature')
            seen.add(key)


def predict(row, model, threshold):
    candidates = choices(row)
    if not candidates:
        return row['ordered_keys']
    probabilities = model.predict_proba([c['features'] for c in candidates])[:, 1]
    winner = int(np.argmax(probabilities))
    return promote(row['ordered_keys'], candidates[winner]['key']) if probabilities[winner] >= threshold else row['ordered_keys']


def summarize(rows, model, threshold, bootstrap=False):
    before = np.array([rr(r, r['ordered_keys']) for r in rows])
    orders = [predict(r, model, threshold) for r in rows]
    after = np.array([rr(r, order) for r, order in zip(rows, orders)])
    delta = after - before
    gains = {r['scaffold'] for r, d in zip(rows, delta) if d > 0}
    result = dict(n=len(rows), baseline=float(before.mean()), treatment=float(after.mean()),
                  delta=float(delta.mean()), wins=int((delta > 0).sum()), losses=int((delta < 0).sum()),
                  gain_scaffolds=len(gains), top1_before=float((before == 1).mean()),
                  top1_after=float((after == 1).mean()), top3=float((after >= 1/3).mean()),
                  top25=float((after > 0).mean()),
                  affected=[dict(molecule_id=r['molecule_id'], before=float(b), after=float(a),
                                 old_leader=r['ordered_keys'][0], new_leader=o[0])
                            for r, b, a, o in zip(rows, before, after, orders) if o != r['ordered_keys']])
    if bootstrap:
        rng = np.random.default_rng(20261124)
        result['ci95'] = np.quantile([rng.choice(delta, len(delta)).mean() for _ in range(10000)], [.025, .975]).tolist()
        families = sorted({r['scaffold'] for r in rows})
        sums = np.array([sum(d for r, d in zip(rows, delta) if r['scaffold'] == s) for s in families])
        counts = np.array([sum(r['scaffold'] == s for r in rows) for s in families])
        samples = []
        for _ in range(10000):
            index = rng.integers(0, len(families), len(families))
            samples.append(sums[index].sum() / counts[index].sum())
        result['scaffold_ci95'] = np.quantile(samples, [.025, .975]).tolist()
    return result


def run(cache, manifest, out):
    rows = [json.loads(line) for line in cache.read_text().splitlines() if line.strip()]
    if not rows:
        out.mkdir(parents=True, exist_ok=True)
        return dict(decision='HOLD', reason='No eligible validation molecules')
    validate(rows, manifest['feature_names'])
    parts = {s: [r for r in rows if r['split'] == s] for s in ('fit', 'dev', 'locked')}
    dev = parts['dev'] or rows
    ceiling = np.mean([max([rr(r, promote(r['ordered_keys'], c['key'])) - rr(r, r['ordered_keys']) for c in choices(r)] + [0]) for r in dev])
    ranks = {'rank1': 0, 'rank2_5': 0, 'rank6_25': 0, 'absent': 0}
    for row in dev:
        rank = next((i for i, key in enumerate(row['ordered_keys'], 1) if key == row['truth_key']), None)
        bucket = 'absent' if rank is None else 'rank1' if rank == 1 else 'rank2_5' if rank <= 5 else 'rank6_25'
        ranks[bucket] += 1
    result = dict(decision='HOLD', development_ceiling=float(ceiling), rank_errors=ranks,
                  target_gap=max(0, manifest.get('target_score', .524) - manifest.get('personal_control', .505)))
    out.mkdir(parents=True, exist_ok=True)
    required = ['reference_exclusions_verified', 'training_exclusions_verified', 'final_writer_verified',
                'p5_executed', 'disabled_parity_verified', 'representative']
    audited = manifest.get('rdkit') == '2026.03.3' and all(manifest.get(k) is True for k in required)
    result['provenance_complete'] = audited
    result['unverified'] = [k for k in required if manifest.get(k) is not True]
    if manifest.get('rdkit') != '2026.03.3':
        result['unverified'].append('official_rdkit_version')
    if not audited and not manifest.get('allow_exploratory_fit', False):
        result['reason'] = 'Provenance incomplete; opportunity report only'
        return result
    if not all(parts.values()):
        result['reason'] = 'Opportunity measured; all three independent splits required for fitting'
        return result
    x, y, weights = [], [], []
    for row in parts['fit']:
        informative = [c for c in choices(row) if (c['key'] == row['truth_key']) != (row['ordered_keys'][0] == row['truth_key'])]
        for candidate in informative:
            x.append(candidate['features'])
            y.append(int(candidate['key'] == row['truth_key']))
            weights.append(1 / len(informative))
    if len(set(y)) != 2:
        result['reason'] = 'Insufficient positive and negative preference pairs'
        return result
    model = make_pipeline(SimpleImputer(add_indicator=True, keep_empty_features=True), StandardScaler(),
                          LogisticRegression(C=1, max_iter=2000, random_state=0))
    model.fit(x, y, logisticregression__sample_weight=weights)
    trials = [(t, summarize(dev, model, t)) for t in (.7, .8, .9, 1.01)]
    threshold, development = max(trials, key=lambda v: (v[1]['delta'], -len(v[1]['affected']), v[0]))
    joblib.dump(model, out / 'challenger.joblib')
    frozen = dict(threshold=threshold, feature_names=manifest['feature_names'], development=development,
                  cache_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),
                  model_sha256=hashlib.sha256((out / 'challenger.joblib').read_bytes()).hexdigest())
    frozen_path = out / 'frozen_rule.json'
    with frozen_path.open('x') as f:
        json.dump(frozen, f, indent=2)
    locked = summarize(parts['locked'], model, threshold, bootstrap=True)
    result.update(development=development, locked=locked)
    if locked['delta'] >= .008 and locked['ci95'][0] > 0 and locked['scaffold_ci95'][0] > 0 and locked['gain_scaffolds'] >= 2:
        result['decision'] = ('VALIDATION_PASSED_PENDING_FULL_RUNTIME_REHEARSAL' if audited
                              else 'EXPLORATORY_GAIN_PROVENANCE_REVIEW_REQUIRED')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('Use a fresh output directory to preserve the locked experiment')
    result = run(args.cache, json.loads(args.manifest.read_text()), args.out)
    (args.out / 'evaluation.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
