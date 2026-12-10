"""Fixed, label-blind pooling of spectral evidence across adducts."""
import numpy as np

def rank_query(spectra, logits, masses, keys, packed, nbits):
    ids = []
    windows = []
    for s in spectra:
        mass = s['mass']
        lo, hi = np.searchsorted(masses, mass * np.array([1-10e-6,1+10e-6]))
        window = np.arange(lo, hi)
        windows.append(window)
        ids.extend(window)
    union = np.unique(np.asarray(ids, dtype=int))
    if not len(union):
        return [], []
    bits = np.unpackbits(packed[union],axis=1,bitorder='big')[:,:nbits].astype(np.float32)
    scores = bits @ logits.T
    evidence = {}
    for j,(s,window) in enumerate(zip(spectra,windows)):
        positions = np.searchsorted(union,window)
        v = np.full(len(union), -4.)
        if len(positions):
            a = scores[positions,j]
            v[positions] = np.clip((a-a.mean())/max(float(a.std()),1e-6),-3,3)
        evidence.setdefault(s['adduct'],[]).append(v)
    votes=np.stack([np.median(values,axis=0) for values in evidence.values()])
    consensus=np.mean(votes,axis=0)
    def unique(rows):
        return list(dict.fromkeys(keys[rows]))[:25]
    first=np.searchsorted(union,windows[0])
    base=unique(union[first[np.argsort(-scores[first,0],kind='stable')]])
    if len(spectra)==1:
        return base,base
    return base,unique(union[np.lexsort((-scores[:,0],-consensus))])

