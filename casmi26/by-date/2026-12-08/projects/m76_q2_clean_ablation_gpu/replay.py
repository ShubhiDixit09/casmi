"""CPU replay primitives for the M76 Q2 score cache."""
from collections import defaultdict
from math import isfinite
from random import Random
from statistics import fmean, pstdev

NEURAL = ('v10', 'v9', 'v7_crossphys', 'v11')
PHYSICS = ('iceberg', 'glacier', 'fiora')


def pool_physics(rows, metric, sparse_weight=1.0):
    """Pool each model independently, with replicate eligibility per query and arm."""
    groups = defaultdict(list)
    has_rich = set()
    for row in rows:
        group = row['query_id'], row['blind'], row['channel']
        if row[metric] is not None and isfinite(row[metric]):
            groups[(*group, row['smiles'])].append(row)
            if row['n_peaks_strong'] >= 5:
                has_rich.add(group)
    result = {}
    for key, records in groups.items():
        weights = [
            sparse_weight if key[:3] in has_rich and row['n_peaks_strong'] < 5 else 1.0
            for row in records
        ]
        total = sum(weights)
        if total:
            result[key] = sum(w * row[metric] for w, row in zip(weights, records)) / total
    return result


def standardize(ranking, scores):
    finite = {s: scores[s] for s in ranking if scores.get(s) is not None and isfinite(scores[s])}
    if len(finite) < 2:
        return {}
    center = fmean(finite.values())
    spread = pstdev(finite.values())
    return {s: (v - center) / spread if spread > 1e-9 else 0.0 for s, v in finite.items()}


def unanimous_swap(ranking, channels, direct_sim, threshold, identity, formula, *, allow_physics):
    """Promote one same-formula challenger using only the current molecule."""
    if len(ranking) < 2 or direct_sim is None or not isfinite(direct_sim) or direct_sim >= .80:
        return ranking
    leader = ranking[0]
    lead_key, lead_formula = identity(leader), formula(leader)
    if lead_key is None or lead_formula is None:
        return ranking
    active = list(NEURAL)
    covered = [name for name in PHYSICS[:2] if any(
        v is not None and isfinite(v) for v in channels.get(name, {}).values()
    )]
    if covered:
        if not allow_physics or len(covered) != 2:
            return ranking
        active.extend(covered)
    scores = [standardize(ranking, channels.get(name, {})) for name in active]
    if not all(leader in values for values in scores):
        return ranking
    eligible = []
    for rank, candidate in enumerate(ranking[1:], 1):
        key = identity(candidate)
        if key is None or key == lead_key or formula(candidate) != lead_formula:
            continue
        if not all(candidate in values for values in scores):
            continue
        margins = [values[candidate] - values[leader] for values in scores]
        if min(margins) > 0 and min(margins) >= threshold:
            eligible.append((min(margins), fmean(margins), -rank))
    if not eligible:
        return ranking
    rank = -max(eligible)[2]
    return [ranking[rank], leader, *ranking[1:rank], *ranking[rank + 1:]]


def reciprocal(ranking, truth, identity):
    keys = list(dict.fromkeys(k for s in ranking[:25] if (k := identity(s))))
    return 1 / (keys.index(truth) + 1) if truth in keys else 0.0


def emit_score(arm, baseline, real, blind, truth, direct, regime, identity):
    ids = sorted(baseline)
    if set(ids) != set(truth) or set(real) != set(ids):
        raise ValueError('Unaligned scorecard inputs')
    paired = [] if blind is None else sorted(blind)
    observed = {q: reciprocal(real[q], truth[q], identity) for q in ids}
    base = {q: reciprocal(baseline[q], truth[q], identity) for q in ids}
    diff = [observed[q] - base[q] for q in ids]
    rng = Random(109)
    distribution = sorted(fmean(rng.choices(diff, k=len(diff))) for _ in range(1000))
    def mean_if(select):
        values = [observed[q] for q in ids if select(q)]
        return fmean(values) if values else float('nan')
    blind_delta = fmean(observed[q] - reciprocal(blind[q], truth[q], identity) for q in paired) if paired else float('nan')
    flips = sum(identity(real[q][0]) != identity(baseline[q][0]) for q in ids if real[q] and baseline[q])
    ge = mean_if(lambda q: q in direct and direct[q] >= .80)
    lt = mean_if(lambda q: q in direct and direct[q] < .80)
    neg = mean_if(lambda q: regime[q] == 'Regime_C_neg')
    print(f'M76_Q2_ABL|arm={arm}|n={len(ids)}|MRR25={fmean(observed.values()):.6f}|delta={fmean(diff):.6f}'
          f'|lo={distribution[24]:.6f}|hi={distribution[974]:.6f}|C_neg={neg:.6f}|live_ge80={ge:.6f}|live_lt80={lt:.6f}'
          f'|rank1_flips={flips}|rescues={sum(d>0 for d in diff)}|damages={sum(d<0 for d in diff)}'
          f'|blind_n={len(paired)}|blind_delta={blind_delta:.6f}', flush=True)
