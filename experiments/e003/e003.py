"""CASMI E003. Import the functions in an internet-off Kaggle notebook."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
import pandas as pd

ADDUCTS = {'[M+H]+', '[M+Na]+', '[M+K]+', '[M+NH4]+', '[M-H]-', '[M+HCOO]-'}
RULES = [(score, margin) for score in (.75, .85, .92) for margin in (.03, .07)]


@lru_cache(maxsize=100_000)
def connectivity(smiles):
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    return Chem.MolToInchiKey(_canonicalizer().Canonicalize(mol))[:14]


@lru_cache(maxsize=1)
def _canonicalizer():
    import rdkit
    from rdkit.Chem.MolStandardize import rdMolStandardize
    if rdkit.__version__ != '2026.03.3':
        raise RuntimeError(f'Expected scoring RDKit 2026.03.3, found {rdkit.__version__}')
    return rdMolStandardize.TautomerEnumerator()


@dataclass
class Spectrum:
    mz: np.ndarray
    intensity: np.ndarray
    precursor: float
    adduct: str
    record: str
    view: str = ''
    smiles: str = ''


def spectrum(mz, intensity, precursor, adduct, record, view='', smiles=''):
    adduct = str(adduct).strip().replace(' ', '')
    if adduct not in ADDUCTS or not math.isfinite(precursor) or precursor <= 0:
        return None
    mz, intensity = np.asarray(mz, float), np.asarray(intensity, float)
    ok = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
    ok &= mz < precursor - .02
    mz, intensity = mz[ok], intensity[ok]
    if len(mz) < 4:
        return None
    order = np.argsort(mz)
    return Spectrum(mz[order], intensity[order] / intensity.sum(),
                    precursor, adduct, record, str(view), smiles)


def fingerprint(scan):
    return (scan.adduct, tuple(np.round(scan.mz, 5)),
            tuple(np.round(scan.intensity, 6)))


def similarity(query, ref, method, tolerance=.015):
    q, r = query.intensity, ref.intensity
    if method == 'entropy':
        def weight(p):
            entropy = -np.sum(p * np.log(p))
            weighted = p ** (.25 + .25 * entropy) if entropy < 3 else p
            return weighted / weighted.sum()
        q, r = weight(q), weight(r)
    start = np.searchsorted(ref.mz, query.mz - tolerance)
    end = np.searchsorted(ref.mz, query.mz + tolerance, side='right')
    pairs = []
    for i, (lo, hi) in enumerate(zip(start, end)):
        for j in range(lo, hi):
            a, b = q[i], r[j]
            value = (a + b)*np.log2(a + b) - a*np.log2(a) - b*np.log2(b) if method == 'entropy' else np.sqrt(a*b)
            pairs.append((value, i, j))
    used_q, used_r, score = set(), set(), 0.
    for value, i, j in sorted(pairs, reverse=True):
        if i not in used_q and j not in used_r:
            score += value
            used_q.add(i)
            used_r.add(j)
    return (score / 2 if method == 'entropy' else score), len(used_q)


class ReferenceIndex:
    def __init__(self, refs):
        by_adduct = defaultdict(list)
        for ref in refs:
            if ref is not None:
                by_adduct[ref.adduct].append(ref)
        self.groups = {}
        for adduct, scans in by_adduct.items():
            scans.sort(key=lambda s: s.precursor)
            self.groups[adduct] = np.array([s.precursor for s in scans]), scans

    def compatible(self, query):
        masses, scans = self.groups.get(query.adduct, (np.array([]), []))
        tol = query.precursor * 1e-5
        lo, hi = np.searchsorted(masses, (query.precursor-tol, query.precursor+tol),
                                 side='left')
        hi = np.searchsorted(masses, query.precursor+tol, side='right')
        return scans[lo:hi]


def evidence(queries, index, key=connectivity):
    """Get per-view winners and an optimistic candidate-coverage bound."""
    distinct = {}
    for scan in queries:
        if scan is not None:
            distinct.setdefault(fingerprint(scan), scan)
    views = list(distinct.values())
    signatures = set(distinct)
    votes = defaultdict(list)
    possible = defaultdict(set)
    compatible = False
    for scan in views:
        best = {'cosine': {}, 'entropy': {}}
        for ref in index.compatible(scan):
            if fingerprint(ref) in signatures:
                continue
            compatible = True
            try:
                structure = key(ref.smiles)
            except ValueError:
                continue
            for method, hits in best.items():
                score, matches = similarity(scan, ref, method)
                if matches >= 4:
                    if scan.view:
                        possible[structure].add(scan.view)
                    if structure not in hits or score > hits[structure][0]:
                        hits[structure] = score, ref
        for method, hits in best.items():
            ranked = sorted(hits.items(), key=lambda item: -item[1][0])
            if not ranked or not scan.view:
                continue
            structure, (score, ref) = ranked[0]
            margin = score - (ranked[1][1][0] if len(ranked) > 1 else 0)
            if margin > 1e-9:
                votes[method].append((structure, score, margin, ref.smiles, scan.view, ref.record))
    return votes, possible, (len({s.view for s in views if s.view}), compatible)


def propose(votes, minimum, margin):
    groups = defaultdict(dict)
    for key, score, gap, smiles, view, record in votes:
        if score >= minimum and gap >= margin:
            if view not in groups[key] or score > groups[key][view][0]:
                groups[key][view] = score, smiles, record
    agreeing = [group for group in groups.values() if len(group) >= 2]
    if len(agreeing) != 1:
        return None, []
    support = list(agreeing[0].values())
    return max(support)[1], [record for _, _, record in support]


def rerank(row, candidate, key=connectivity):
    original = row.split(';')
    if not candidate or key(candidate) in {key(s) for s in original[:2]}:
        return row
    ordered, seen = [], set()
    for smiles in [original[0], candidate, *original[1:]]:
        structure = key(smiles)
        if structure not in seen:
            ordered.append(smiles)
            seen.add(structure)
    return ';'.join(ordered[:25])


def rank(row, truth, key):
    return next((i for i, smiles in enumerate(row.split(';')[:25], 1)
                 if key(smiles) == truth), 0)


def rr(position):
    return 1/position if position else 0.


def evaluate(baseline, labels, queries, index, *, fold_safe=False, key=connectivity):
    """labels columns: molecule_id, smiles, split ('dev' or 'locked')."""
    if baseline.molecule_id.duplicated().any() or labels.molecule_id.duplicated().any():
        raise ValueError('Molecule IDs must be unique in baseline and labels.')
    panel = labels.merge(baseline, on='molecule_id', suffixes=('_true', '_base'),
                         validate='one_to_one')
    if len(panel) != len(labels) or set(panel.split) != {'dev', 'locked'}:
        raise ValueError('Both splits and matching baseline rows are required.')
    truth_sets = panel.groupby('split').smiles_true.apply(lambda x: {key(s) for s in x})
    if truth_sets['dev'] & truth_sets['locked']:
        raise ValueError('Canonical connectivity overlaps between validation splits.')
    cache, details = {}, []
    for row in panel.itertuples(index=False):
        truth = key(row.smiles_true)
        old = rank(row.smiles_base, truth, key)
        votes, possible, (views, covered) = evidence(queries.get(row.molecule_id, []), index, key)
        ceiling = max(0., .5 - rr(old)) if len(possible.get(truth, ())) >= 2 else 0.
        cache[row.molecule_id] = votes, old, truth, ceiling, views, covered

    dev = panel[panel.split == 'dev']
    locked = panel[panel.split == 'locked']
    ceilings = {split: float(np.mean([cache[mid][3] for mid in rows.molecule_id]))
                for split, rows in [('dev', dev), ('locked', locked)]}
    report = {'oracle_delta': ceilings, 'fold_safe': fold_safe,
              'coverage': dict(Counter(
                  f"views_ge_two={views >= 2},compatible_ref={covered}"
                  for _, _, _, _, views, covered in cache.values()))}

    def compare(rows, method, rule, collect=False):
        deltas = []
        for row in rows.itertuples(index=False):
            votes, old, truth, ceiling, views, covered = cache[row.molecule_id]
            candidate, refs = propose(votes[method], *rule)
            changed = rerank(row.smiles_base, candidate, key)
            assert changed.split(';')[0] == row.smiles_base.split(';')[0]
            new = rank(changed, truth, key)
            deltas.append(rr(new) - rr(old))
            if collect:
                details.append(dict(molecule_id=row.molecule_id, method=method,
                                    old_rank=old, new_rank=new, delta=deltas[-1],
                                    changed=changed != row.smiles_base, refs=refs,
                                    views=views, covered=covered, oracle_delta=ceiling))
        return np.array(deltas)

    if ceilings['dev'] < .002:
        report['decision'] = 'stop_dev_oracle_below_gate'
        return report, pd.DataFrame(details)
    for method in ('cosine', 'entropy'):
        rule = max(RULES, key=lambda rule: (compare(dev, method, rule).mean(), *rule))
        delta = compare(locked, method, rule, True)
        rng = np.random.default_rng(20261121)
        bootstrap = [rng.choice(delta, len(delta), replace=True).mean() for _ in range(2000)]
        lower, upper = np.quantile(bootstrap, [.025, .975])
        rows = [r for r in details if r['method'] == method]
        report[method] = dict(rule=list(rule), delta=float(delta.mean()),
                              ci95=[float(lower), float(upper)],
                              baseline_mrr=float(np.mean([rr(r['old_rank']) for r in rows])),
                              mrr=float(np.mean([rr(r['new_rank']) for r in rows])),
                              top1=float(np.mean([r['new_rank'] == 1 for r in rows])),
                              recall25=float(np.mean([r['new_rank'] > 0 for r in rows])),
                              changed=sum(r['changed'] for r in rows),
                              rescued=sum(r['old_rank'] == 0 and r['new_rank'] > 0 for r in rows),
                              harmed=int((delta < 0).sum()), helped=int((delta > 0).sum()),
                              passes=bool(fold_safe and delta.mean() >= .002 and lower > 0
                                          and (delta > 0).sum() >= 2))
    passing = [m for m in ('cosine', 'entropy') if report[m]['passes']]
    report['decision'] = passing[0] if passing else 'hold'
    return report, pd.DataFrame(details)


def view_id(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        energies = sorted({float(item) for item in value if item is not None
                           and math.isfinite(float(item))})
        return ','.join(format(item, '.12g') for item in energies)
    return '' if pd.isna(value) else str(value)


def load_queries(path, *, view_column):
    columns = ['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities',
               'precursor_mz', 'adduct']
    frame = pd.read_parquet(path, columns=list(dict.fromkeys([*columns, view_column])))
    result = defaultdict(list)
    for i, row in enumerate(frame.itertuples(index=False)):
        view = view_id(getattr(row, view_column))
        result[str(row.molecule_id)].append(spectrum(
            row.ms2_mzs, row.ms2_normalized_intensities, row.precursor_mz,
            row.adduct, f'query-row:{i}',
            view))
    return result


def load_gnps(directory):
    """Load the attached GNPS rebuild. Verify adduct metadata before scoring."""
    from pathlib import Path
    root = Path(directory)
    frame = pd.read_parquet(root / 'ext_meta.parquet')
    masses = np.load(root / 'ext_mz.npy', mmap_mode='r')
    intensities = np.load(root / 'ext_in.npy', mmap_mode='r')
    if not len(frame) == len(masses) == len(intensities):
        raise ValueError('GNPS peak array lengths differ from metadata.')
    adduct_col = next((c for c in ('adduct', 'precursor_type', 'adduct_type')
                       if c in frame), None)
    if adduct_col is None:
        raise ValueError(f'GNPS metadata lacks explicit adducts. Columns: {list(frame)}')
    seen = set()
    for i, row in enumerate(frame.itertuples(index=False)):
        source = getattr(row, 'source_library', 'gnps')
        provenance = getattr(row, 'source_id', None)
        rid = f'{source}:{provenance}' if pd.notna(provenance) else f'gnps-row:{i}'
        if rid in seen:
            continue
        scan = spectrum(masses[i], np.square(intensities[i], dtype=float), row.precursor_mz,
                        getattr(row, adduct_col), rid, smiles=row.normalized_smiles)
        if scan is not None:
            seen.add(rid)
            yield scan


def main():
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queries', required=True)
    parser.add_argument('--view-column', required=True)
    parser.add_argument('--gnps', required=True)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--labels', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--fold-safe', action='store_true',
                        help='Set only after auditing E002 training inputs and validation overlap.')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    baseline = pd.read_csv(args.baseline, dtype=str, keep_default_na=False)
    labels = pd.read_csv(args.labels, dtype=str, keep_default_na=False)
    queries = load_queries(args.queries, view_column=args.view_column)
    index = ReferenceIndex(load_gnps(args.gnps))
    report, details = evaluate(baseline, labels, queries, index, fold_safe=args.fold_safe)
    (out / 'report.json').write_text(json.dumps(report, indent=2))
    details.to_csv(out / 'molecule_audit.csv', index=False)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
