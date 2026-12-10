"""Paired spectrum scores for FIORA benchmark and its shuffled control."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import xlogy


def clean_peaks(mz, intensity):
    mz, intensity = np.asarray(mz, float), np.asarray(intensity, float)
    if mz.ndim != 1 or intensity.ndim != 1 or mz.shape != intensity.shape:
        raise ValueError("Expected aligned 1D peak arrays")
    good = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
    return mz[good], intensity[good]


def score_pair(observed, predicted, ppm=10.):
    """One-to-one Hungarian peak matching with sqrt-cosine and entropy."""
    obs_mz, obs_it = clean_peaks(*observed)
    pred_mz, pred_it = clean_peaks(*predicted)
    if not len(obs_it) or not len(pred_it):
        return 0., 0.
    p, q = obs_it/obs_it.sum(), pred_it/pred_it.sum()
    weights = np.sqrt(p[:, None]*q[None, :])
    possible = np.abs(obs_mz[:, None]-pred_mz[None, :]) <= obs_mz[:, None] * ppm * 1e-6
    rows, cols = linear_sum_assignment(np.where(possible, weights, 0.), maximize=True)
    keep = possible[rows, cols]
    rows, cols = rows[keep], cols[keep]
    sqrt_cosine = float(weights[rows, cols].sum())
    missing_p = np.ones(len(p), bool)
    missing_q = np.ones(len(q), bool)
    missing_p[rows] = False
    missing_q[cols] = False
    mixed = np.concatenate(((p[rows]+q[cols])*.5, p[missing_p]*.5, q[missing_q]*.5))
    divergence = -xlogy(mixed, mixed).sum() + .5 * (xlogy(p,p).sum()+xlogy(q,q).sum())
    entropy = float(np.clip(1. - divergence/np.log(2.), 0., 1.))
    return sqrt_cosine, entropy


def deranged_controls(keys, seed):
    """Reassign different molecules within the caller's one-adduct stratum."""
    keys = list(keys)
    if len(set(keys)) != len(keys) or len(keys) < 2:
        raise ValueError("Blind control requires distinct molecule identities")
    rng = np.random.default_rng(seed)
    index = rng.permutation(len(keys))
    return {keys[i]: keys[j] for i,j in zip(index, np.roll(index, 1))}
