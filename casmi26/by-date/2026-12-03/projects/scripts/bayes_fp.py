"""Calibrated independent and Chow-Liu scores for binary fingerprints."""

import numpy as np
from scipy.special import expit, logit, xlogy


EPS = 1e-7


def fit_calibration(z, y, steps=120):
    """One positive temperature and regularized per-bit offsets."""
    z = np.asarray(z, np.float32)
    y = np.asarray(y, np.float32)
    intercept = np.zeros(z.shape[1], np.float32)
    scale = 1.
    for _ in range(steps):
        err = expit(z * scale + intercept) - y
        intercept -= .5 * (err.mean(axis=0) + .005 * intercept)
        scale = float(np.clip(scale - .2*np.mean(err*z), .02, 20.))
    pred = z * scale + intercept >= 0
    pos, neg = y.sum(axis=0), (1-y).sum(axis=0)
    sens = np.clip((np.sum(pred*y, axis=0)+1)/(pos+2), .01, .99)
    spec = np.clip((np.sum((~pred)*(1-y), axis=0)+1)/(neg+2), .01, .99)
    return scale, intercept, sens, spec


def chow_liu(packed, selected, nbits):
    """All-pairs empirical MI, then exact dense maximum spanning tree (Prim)."""
    if len(selected) < 2:
        raise ValueError("Tree fit requires at least two structures")
    counts = np.zeros((nbits,nbits),np.float32)
    for i in range(0,len(selected),8192):
        x = np.unpackbits(packed[selected[i:i+8192]],axis=1)[:,:nbits].astype(np.float32)
        counts += x.T @ x
    counts /= len(selected)
    m = counts.diagonal().copy()
    mi = np.empty_like(counts)
    for i in range(0,nbits,128):
        a,b = m[i:i+128,None],m[None,:]
        q11 = counts[i:i+128]
        block = np.zeros_like(q11)
        for q, q_ind in ((q11,a*b),(a-q11,a*(1-b)),(b-q11,(1-a)*b),(1-a-b+q11,(1-a)*(1-b))):
            q = np.clip(q,0,1)
            block += xlogy(q,q)-q*np.log(np.maximum(q_ind,np.finfo(np.float32).tiny))
        mi[i:i+128] = np.maximum(block,0)
    root = int(np.argmax(m*(1-m)))
    used = np.zeros(nbits,bool)
    used[root] = True
    best = mi[root].copy()
    parent = np.full(nbits,root,dtype=np.int32)
    best[root] = -np.inf
    for _ in range(nbits-1):
        v = int(np.argmax(best))
        used[v] = True
        better = (~used)&(mi[v]>best)
        parent[better] = v
        best[better] = mi[v,better]
        best[v] = -np.inf
    child = np.flatnonzero(np.arange(nbits)!=root)
    par = parent[child]
    return root,par,child,counts[par,child]-m[par]*m[child],m


def scores(x, z, calibration, tree):
    scale, bias, sens, spec = calibration
    root, parent, child, covariance, _ = tree
    p = np.clip(expit(z*scale+bias), EPS, 1-EPS)
    dot = x@z
    platt = x@logit(p) + np.log1p(-p).sum()
    mod1 = .75*np.log(p) + .25*np.where(p>=.5,np.log1p(-sens),0)
    mod0 = .75*np.log1p(-p) + .25*np.where(p<.5,np.log1p(-spec),0)
    modified = x@(mod1-mod0)+mod0.sum()
    a,b = p[parent],p[child]
    q11 = np.clip(a*b+covariance,np.maximum(0,a+b-1),np.minimum(a,b))
    joint = np.array([1-a-b+q11,b-q11,a-q11,q11])
    condition = joint/np.array([1-a,1-a,a,a])
    log_cond = np.log(np.maximum(condition,EPS))
    edge = 2*x[:,parent].astype(np.uint8)+x[:,child].astype(np.uint8)
    value = log_cond[edge,np.arange(len(child))].sum(axis=1)
    value += np.where(x[:,root],np.log(p[root]),np.log1p(-p[root]))
    standard = lambda a: (a-a.mean())/max(float(a.std()),EPS)
    return np.stack((dot,platt,modified,value,.5*standard(dot)+.5*standard(value)),axis=1)
