"""Score experimental peaks by how well they distinguish competing structures."""
from math import sqrt, log, isfinite
from bisect import bisect_left, bisect_right
from functools import lru_cache


@lru_cache(maxsize=4096)
def graph_ions(smiles, adduct):
    from rdkit import Chem
    from atom_mapping import fragment_atoms, PROTON, HYDROGEN
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or adduct not in ('[M+H]+', '[M-H]-') or len(Chem.GetMolFrags(mol)) != 1:
        return ()
    if any(a.GetIsotope() or a.GetFormalCharge() or a.GetNumRadicalElectrons()
           or a.GetAtomicNum() not in {6,7,8,9,15,16,17,35,53} for a in mol.GetAtoms()):
        return ()
    carrier = PROTON if adduct == '[M+H]+' else -PROTON
    masses = {mass + carrier + shift*HYDROGEN for mass, atoms in fragment_atoms(smiles)
              if 1 < len(atoms) < mol.GetNumAtoms() for shift in (-1, 0, 1)}
    return tuple(sorted(m for m in masses if m >= 40))


def score_view(peaks, ions, precursor):
    if not isfinite(precursor) or precursor <= 0 or len(ions) < 2:
        raise ValueError('Invalid precursor or contender set')
    clean = sorted(((m,i) for m,i in peaks if isfinite(m) and isfinite(i)
                    and i>0 and 40<=m<precursor-1.5), key=lambda p:(-p[1],p[0]))
    chosen = []
    for m,i in clean:
        if all(abs(m-x)>max(.005, m*1e-5) for x,_ in chosen):
            chosen.append((m,sqrt(i)))
            if len(chosen)==40:
                break
    hits = {}
    for key, values in ions.items():
        lib = sorted({v for v in values if isfinite(v) and v>0})
        if not lib:
            raise ValueError('Unscorable rival')
        edges = []
        for idx,(mz,weight) in enumerate(chosen):
            tol = max(.005,mz*1e-5)
            for ion in lib[bisect_left(lib,mz-tol):bisect_right(lib,mz+tol)]:
                edges.append((-weight, abs(mz-ion),idx,ion))
        used, matched = set(), set()
        for _,_,idx,ion in sorted(edges):
            if idx not in matched and ion not in used:
                used.add(ion)
                matched.add(idx)
        hits[key] = matched
    freq = [sum(i in h for h in hits.values()) for i in range(len(chosen))]
    total = sum(w for _,w in chosen)
    out = {}
    for key,matched in hits.items():
        rare = sorted(i for i in matched if freq[i]<len(hits))
        score = sum(chosen[i][1]*log((1+len(hits))/(1+freq[i])) for i in rare)
        out[key] = (score/total if total else 0., tuple(chosen[i][0] for i in rare))
    return out


def choose(views, reserve, margin):
    """Caller deduplicates acquisitions and applies chemistry and source eligibility."""
    if not isfinite(margin) or margin <= 0:
        raise ValueError('Invalid margin')
    if len(views)<2 or len(views[0])<2 or any(v.keys()!=views[0].keys() for v in views):
        return None
    winners = set()
    for v in views:
        first,second = sorted(v,key=lambda k:(-v[k][0],k))[:2]
        if first not in reserve or len(set(v[first][1]))<2 or v[first][0]-v[second][0]<margin:
            return None
        winners.add(first)
    return next(iter(winners)) if len(winners)==1 else None
