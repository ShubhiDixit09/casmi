"""Candidate-specific site evidence for compatible single-edit reference pairs."""
import hashlib
import time
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from atom_mapping import annotate_reference, single_edit_sites
from localization import Peak, score_sites
from atom_mapping import PROTON

FEATURE_NAMES=['site_score','site_margin','explained_intensity','informative_peaks','distinct_views']


def candidate_features(candidate_smiles,query_views,references,shuffle_seed=None,deadline=None):
    candidate=Chem.MolFromSmiles(candidate_smiles)
    if candidate is None:
        return [None]*4+[0]
    mass=Descriptors.ExactMolWt(candidate)
    evidence=[]
    signatures=set()
    for reference in references[:3]:
        if deadline is not None and time.monotonic()>=deadline:
            break
        molecule=Chem.MolFromSmiles(reference['smiles'])
        if molecule is None:
            continue
        sites=single_edit_sites(reference['smiles'],candidate_smiles)
        if not sites:
            continue
        delta=mass-Descriptors.ExactMolWt(molecule)
        annotated=annotate_reference(reference['smiles'],reference['mz'],reference['intensity'],reference['adduct'])
        if shuffle_seed is not None:
            # Preserve mass alignment and peak weights while permuting atom membership.
            salt=hashlib.sha256((reference['smiles']+str(shuffle_seed)).encode()).digest()
            rng=np.random.default_rng(int.from_bytes(salt[:8],'little'))
            permutation=rng.permutation(molecule.GetNumAtoms())
            annotated=[Peak(p.mz,p.intensity,tuple(frozenset(int(permutation[a]) for a in group)
                                                    for group in p.assignments)) for p in annotated]
        seen_views=set()
        for view in query_views:
            if view['adduct']!=reference['adduct']:
                continue
            precursor=float(view['precursor_mz'])
            neutral=precursor-PROTON if view['adduct']=='[M+H]+' else precursor+PROTON
            if abs(neutral-mass)>max(.003,mass*10e-6):
                continue
            mz=np.asarray(view['mz'],float);intensity=np.asarray(view['intensity'],float)
            keep=np.isfinite(mz)&np.isfinite(intensity)&(intensity>0)&(mz<precursor-1.5)
            mz,intensity=mz[keep],intensity[keep]
            signature=hashlib.sha256(mz.tobytes()+intensity.tobytes()).hexdigest()
            if signature in seen_views:
                continue
            seen_views.add(signature)
            scored=score_sites([Peak(float(m),float(i)) for m,i in zip(mz,intensity)],annotated,
                               delta,range(molecule.GetNumAtoms()))
            if scored['status']!='scored':
                continue
            scores=scored['sites']
            selected=max((scores[str(s)] for s in sites),key=lambda x:x['score'])
            others=[v['score'] for k,v in scores.items() if int(k) not in sites]
            if not selected['informative_peaks']:
                continue
            signatures.add(signature)
            evidence.append([selected['score'],selected['score']-max(others,default=0),
                             scored['explained_intensity'],selected['informative_peaks']])
    if not evidence:
        return [None]*4+[0]
    # Every compatible reference is capped to three by the caller. Median reduces
    # the influence of a single favorable alignment across acquisition views.
    return np.median(np.asarray(evidence,float),axis=0).tolist()+[len(signatures)]
