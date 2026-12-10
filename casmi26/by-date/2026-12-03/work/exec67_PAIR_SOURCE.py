
def pair_score(qm,qi,pm,pi):
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    qm,qi,pm,pi=map(lambda x:np.asarray(x,dtype=float),(qm,qi,pm,pi))
    if not len(qi) or not len(pi):
        return 0.,0.
    qi=np.sqrt(np.maximum(qi,0));pi=np.sqrt(np.maximum(pi,0))
    bounds=np.maximum(.01,qm[:,None]*20e-6)
    ok=abs(qm[:,None]-pm[None,:])<=bounds
    weights=qi[:,None]*pi[None,:]
    left,right=linear_sum_assignment(np.where(ok,weights,0.),maximize=True)
    keep=ok[left,right]
    denom=max(np.linalg.norm(qi)*np.linalg.norm(pi),1e-12)
    return float(weights[left[keep],right[keep]].sum()/denom),float(keep.sum()/len(qm))
