"""A bounded challenger for an existing ordered top-25 shortlist."""
import numpy as np

def proposal(scores):
    scores = np.asarray(scores, dtype=float)
    order = np.arange(len(scores))
    if len(scores) < 3 or not np.isfinite(scores).all() or scores.std() < 1e-8:
        return order, None
    z = (scores - scores.mean()) / scores.std()
    # One promotion within the top five. Every other candidate keeps its relative order.
    top = min(5, len(z))
    winner = int(np.argmax(z[:top]))
    if winner == 0:
        return order, None
    changed = np.r_[winner, order[:winner], order[winner+1:]]
    margin = z[winner] - z[0]
    features = [margin, z[winner] - np.partition(z[:top], -2)[-2], winner / 4,
                z[0], z[winner], len(z) / 25]
    return changed, features

def apply_override(scores, model):
    order, x = proposal(scores)
    if x is not None and float(np.dot(x, model['coef']) + model['intercept']) > model['threshold']:
        return order
    return np.arange(len(scores))
