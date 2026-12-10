
def pair_score(qm,qi,pm,pi):
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    qm,qi,pm,pi=map(lambda x:np.asarray(x,dtype=float),(qm,qi,pm,pi))
    if not len(qi) or not len(pi):
        return 0.,0.,0
    qi=np.sqrt(np.maximum(qi,0));pi=np.sqrt(np.maximum(pi,0))
    bounds=np.maximum(.01,qm[:,None]*20e-6)
    ok=abs(qm[:,None]-pm[None,:])<=bounds
    weights=qi[:,None]*pi[None,:]
    left,right=linear_sum_assignment(np.where(ok,weights,0.),maximize=True)
    keep=ok[left,right]
    denom=max(np.linalg.norm(qi)*np.linalg.norm(pi),1e-12)
    return float(weights[left[keep],right[keep]].sum()/denom),float(keep.sum()/len(qm)),int(keep.sum())

def add_raw_capture(source):
    """Keep the original score output and collect Fork 3 scores from the same predictions."""
    import ast
    from inspect import getsource

    definitions = {node.name: node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
    blocks = []
    for name in ('prep_spectrum', 'molecule_plan', 'score_molecule'):
        block = ast.get_source_segment(source, definitions[name])
        block = block.replace(f'def {name}(', f'def raw_{name}(', 1)
        block = block.replace('POWER, ENTW)', 'POWER, False)')
        block = block.replace('qm, qp = prep_spectrum(sp)', 'qm, qp = raw_prep_spectrum(sp)')
        if name == 'score_molecule':
            block = block.replace('entropy_sim(qm, qp, pm, pp, TOL, PPM)', 'pair_score(qm, qp, pm, pp)')
            block = block.replace('if np.isfinite(s):', 'if np.isfinite(s).all():')
            block = block.replace('float(np.mean(sims)) if sims else None',
                                  'summarize_raw(sims)')
        blocks.append(block)

    def replace_once(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f'Unexpected runner layout for {old!r}')
        source = source.replace(old, new, 1)

    main = definitions['main']
    lines = source.splitlines(keepends=True)
    lines.insert(main.lineno - 1, '\n'.join([getsource(pair_score), getsource(summarize_raw), *blocks]) + '\n\n')
    source = ''.join(lines)
    replace_once('    def done(status):', '    raw_plans, raw_scores = {}, {}\n\n    def done(status):\n        write_json(a.out + ".raw.json", raw_scores)')
    replace_once('plans[mid] = molecule_plan(mol)', 'plans[mid] = molecule_plan(mol)\n                raw_plans[mid] = raw_molecule_plan(mol)')
    replace_once('result[mid].update(sc)', 'result[mid].update(sc)\n                        raw_scores.setdefault(mid, {}).update(raw_score_molecule(raw_plans[mid], cands, pred.cache))')
    compile(source, '<stage2 physics runner>', 'exec')
    return source


def summarize_raw(scores):
    import numpy as np
    if not scores:
        return dict(covered=False, cosine=None, ratio=None, matches=None)
    cosine, ratio, matches = map(float, np.mean(scores, axis=0))
    return dict(covered=True, cosine=cosine, ratio=ratio, matches=matches)


