"""Replay rank priors on already-computed M76 scores."""
import math


def zscores(values):
    """Standardize finite evidence, assigning zero to absent scores."""
    finite = [x for x in values if x is not None and math.isfinite(x)]
    if len(finite) < 2:
        return [0.] * len(values)
    mean = sum(finite) / len(finite)
    sigma = math.sqrt(sum((x-mean)**2 for x in finite) / (len(finite)-1))
    if sigma <= 1e-12:
        return [0.] * len(values)
    return [(x-mean)/sigma if x is not None and math.isfinite(x) else 0. for x in values]


def zprior_isomers(candidates, formulas, ice, glacier, direct, has_negative, *, dual):
    """Fill the original isomer slots using normalized reciprocal-rank fusion."""
    if len(candidates) != len(formulas):
        raise ValueError('Candidate and formula alignment differs')
    if has_negative and not dual:
        return list(candidates)
    lock = direct is None or not math.isfinite(direct) or direct>=.80
    groups = {}
    for i, f in enumerate(formulas[:25]):
        if f is not None and (i or not lock):
            groups.setdefault(f, []).append(i)
    result = list(candidates)
    for slots in groups.values():
        if len(slots)<2:
            continue
        old = [candidates[i] for i in slots]
        channels = [[scores.get(smiles) for smiles in old] for scores in (ice, glacier)]
        active = [zscores(values) for values in channels
                  if sum(x is not None and math.isfinite(x) for x in values)>=2]
        if not active:
            continue
        fused = [p + .5*sum(channel[i] for channel in active)
                 for i,p in enumerate(zscores([1/(i+1) for i in slots]))]
        if len(active)==2:
            fused = [round(v/1e-9) for v in fused]
        order = sorted(range(len(old)), key=lambda i:(-fused[i],i))
        for slot, index in zip(slots,order):
            result[slot]=old[index]
    return result


def residual_order(candidates, model_z, direct, covered, alpha, *, zprior=False):
    """Keep protected rows unchanged and apply a stable residual sort elsewhere."""
    if direct is None or not math.isfinite(direct) or direct>=.80 or not covered:
        return list(candidates)
    top = list(candidates[:25])
    if len(top)!=len(model_z) or not all(math.isfinite(v) for v in model_z):
        raise ValueError('Stage 2 predictions are nonfinite or misaligned')
    prior = [1/(i+1) for i in range(len(top))]
    if zprior:
        prior = zscores(prior)
    order = sorted(range(len(top)),key=lambda i:(-(prior[i]+alpha*model_z[i]),i))
    return [top[i] for i in order]+list(candidates[25:])
