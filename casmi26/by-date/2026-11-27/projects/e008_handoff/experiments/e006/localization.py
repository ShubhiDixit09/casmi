"""Single-edit site evidence from supplied reference fragment atom assignments.

The caller must verify compatible singly charged ions and an atom-mapped single
edit. Fragment assignments refer to reference atom indices. Ambiguous assignments
share their weight. This module does not infer a chemical edit from mass alone.
"""
from dataclasses import dataclass
from math import isfinite, sqrt


@dataclass(frozen=True)
class Peak:
    mz: float
    intensity: float
    assignments: tuple = ()


def score_sites(query, reference, delta_mass, sites, tolerance_da=.005):
    if not isfinite(delta_mass) or abs(delta_mass) <= 2 * tolerance_da:
        return {'status': 'uninformative_delta', 'sites': {}}
    if tolerance_da <= 0:
        raise ValueError('Positive calibrated tolerance is required')
    for peak in [*query, *reference]:
        if not isfinite(peak.mz) or not isfinite(peak.intensity) or peak.intensity < 0:
            raise ValueError('Invalid peak')
    total = sum(p.intensity for p in query)
    if total <= 0:
        return {'status': 'empty_query', 'sites': {}}
    edges = []
    for qi, q in enumerate(query):
        for ri, r in enumerate(reference):
            if not r.assignments:
                continue
            for shifted, offset in [(False, 0), (True, delta_mass)]:
                error = abs(q.mz-r.mz-offset)
                if error <= tolerance_da:
                    weight = sqrt(q.intensity*r.intensity)
                    edges.append((-weight, error, qi, ri, shifted))
    # One observed peak and one reference peak contribute at most once.
    matches, used_q, used_r = [], set(), set()
    for _, error, qi, ri, shifted in sorted(edges):
        if qi not in used_q and ri not in used_r:
            matches.append((qi, ri, shifted))
            used_q.add(qi)
            used_r.add(ri)
    scores = {}
    for site in sites:
        support = conflict = 0.0
        informative = 0
        for qi, ri, shifted in matches:
            assignments = reference[ri].assignments
            fraction = sum(site in atoms for atoms in assignments)/len(assignments)
            agreement = fraction if shifted else 1-fraction
            # Symmetric, ambiguous assignments supply less localization evidence.
            specificity = abs(2*fraction-1)
            weight = query[qi].intensity/total*specificity
            support += weight*agreement
            conflict += weight*(1-agreement)
            informative += specificity > 0
        scores[str(site)] = dict(support=support, conflict=conflict,
                                 score=support-conflict, informative_peaks=informative)
    return dict(status='scored', sites=scores, matched_peaks=len(matches),
                explained_intensity=sum(query[i].intensity for i in used_q)/total)
