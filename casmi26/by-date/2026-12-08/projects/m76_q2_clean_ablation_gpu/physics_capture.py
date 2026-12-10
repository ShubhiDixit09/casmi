"""Extend verified v4g ICEBERG/GLACIER workers with spectrum-level score capture."""
import ast
from pathlib import Path

PAIR_CODE = """
def _q2_pair(qm, qp, pm, pp):
    from scipy.optimize import linear_sum_assignment
    if not len(qp) or not len(pp):
        return None
    weights = np.sqrt(np.maximum(qp, 0)[:, None] * np.maximum(pp, 0)[None, :])
    allowed = np.abs(qm[:, None] - pm[None, :]) <= np.maximum(TOL, qm[:, None] * PPM * 1e-6)
    lhs, rhs = linear_sum_assignment(np.where(allowed, weights, 0.), maximize=True)
    keep = allowed[lhs, rhs]
    denominator = np.sqrt(np.maximum(qp, 0).sum() * np.maximum(pp, 0).sum())
    return float(weights[lhs[keep], rhs[keep]].sum() / denominator) if denominator else None
"""


def patch_v4g_runner(runner):
    """Each request must represent one spectrum and use that spectrum ID as its request key."""
    path = Path(runner)
    source = path.read_text(encoding='utf-8')
    lines = source.splitlines(keepends=True)
    scorer = next(node for node in ast.parse(source).body
                  if isinstance(node, ast.FunctionDef) and node.name == 'score_molecule')
    block = ''.join(lines[scorer.lineno - 1:scorer.end_lineno])
    old = '''            if np.isfinite(s):'''
    if block.count(old) != 1 or block.count('sims.append(s)') != 1:
        raise ValueError(f'Unexpected spectrum scoring contract in {path}')
    block = block.replace(old, '''            if np.isfinite(s):''')
    block = block.replace('sims.append(s)', 'sims.append([float(s), _q2_pair(qm, qp, pm, pp)])')
    old = 'float(np.mean(sims)) if sims else None'
    if block.count(old) != 1:
        raise ValueError(f'Unexpected spectrum aggregation contract in {path}')
    block = block.replace(old, 'sims[0] if sims else None')
    block = block.replace('        res[c] =', "        if len(sims) > 1: raise ValueError('Expected one spectrum per request')\n        res[c] =")
    lines[scorer.lineno - 1:scorer.end_lineno] = [PAIR_CODE, '\n', block]
    revised = ''.join(lines)
    compile(revised, str(path), 'exec')
    return revised


def patch_fiora_worker(source):
    """Return native cosine plus entropy on the same matching and predictions."""
    old = '    return float(weights[left[keep],right[keep]].sum()/denom),float(keep.sum()/len(qm))'
    if source.count(old) != 1:
        raise ValueError('Unexpected FIORA pair scorer contract')
    revised = source.replace(old, '''
    from scipy.special import xlogy
    oq, op = qi**2, pi**2
    if not oq.sum() or not op.sum():
        return 0., 0.
    oq, op = oq / oq.sum(), op / op.sum()
    li, ri = left[keep], right[keep]
    q_missing, p_missing = np.ones(len(qi), bool), np.ones(len(pi), bool)
    q_missing[li], p_missing[ri] = False, False
    mixed = np.r_[(oq[li] + op[ri]) * .5, oq[q_missing] * .5, op[p_missing] * .5]
    js = -xlogy(mixed, mixed).sum() + .5 * (xlogy(oq, oq).sum() + xlogy(op, op).sum())
    entropy = float(np.clip(1. - js / np.log(2.), 0., 1.))
    return float(weights[li, ri].sum() / denom), entropy
'''.rstrip())
    compile(revised, 'fiora_q2_worker.py', 'exec')
    return revised
