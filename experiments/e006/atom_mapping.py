"""Bounded single-substituent mapping and reference fragment atom annotation."""
from functools import lru_cache
from itertools import combinations
from rdkit import Chem
from rdkit.Chem import rdFMCS
from localization import Peak

PROTON=1.007276466621
HYDROGEN=1.00782503223


@lru_cache(maxsize=4096)
def single_edit_sites(reference_smiles, candidate_smiles, timeout=2):
    reference=Chem.MolFromSmiles(reference_smiles)
    candidate=Chem.MolFromSmiles(candidate_smiles)
    if reference is None or candidate is None:
        return []
    if len(Chem.GetMolFrags(reference))!=1 or len(Chem.GetMolFrags(candidate))!=1:
        return []
    if Chem.GetFormalCharge(reference)!=0 or Chem.GetFormalCharge(candidate)!=0:
        return []
    match=rdFMCS.FindMCS([reference,candidate],timeout=timeout,
                        ringMatchesRingOnly=True,completeRingsOnly=True,
                        bondCompare=rdFMCS.BondCompare.CompareOrderExact)
    if match.canceled or match.numAtoms<max(3,.7*min(reference.GetNumAtoms(),candidate.GetNumAtoms())):
        return []
    core=Chem.MolFromSmarts(match.smartsString)
    if core is None:
        return []
    sites=set()
    for rm in reference.GetSubstructMatches(core,uniquify=False,maxMatches=32):
        for cm in candidate.GetSubstructMatches(core,uniquify=False,maxMatches=32):
            rboundary={atom.GetIdx() for atom in reference.GetAtoms() if atom.GetIdx() in rm
                       and any(n.GetIdx() not in rm for n in atom.GetNeighbors())}
            cboundary={atom.GetIdx() for atom in candidate.GetAtoms() if atom.GetIdx() in cm
                       and any(n.GetIdx() not in cm for n in atom.GetNeighbors())}
            affected=rboundary|{rm[cm.index(a)] for a in cboundary}
            if len(affected)==1:
                sites.update(affected)
    return sorted(sites)


@lru_cache(maxsize=512)
def fragment_atoms(smiles):
    molecule=Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumBonds()>60 or Chem.GetFormalCharge(molecule)!=0:
        return []
    bonds=[bond.GetIdx() for bond in molecule.GetBonds() if not bond.IsInRing()]
    parts={tuple(range(molecule.GetNumAtoms()))}
    for size in (1,2):
        for cuts in combinations(bonds,size):
            broken=Chem.RWMol(molecule)
            for index in cuts:
                bond=molecule.GetBondWithIdx(index)
                broken.RemoveBond(bond.GetBeginAtomIdx(),bond.GetEndAtomIdx())
            parts.update(tuple(sorted(part)) for part in Chem.GetMolFrags(broken,asMols=False))
    table=Chem.GetPeriodicTable()
    output=[]
    for atoms in sorted(parts):
        mass=sum(table.GetMostCommonIsotopeMass(molecule.GetAtomWithIdx(i).GetAtomicNum())+
                 molecule.GetAtomWithIdx(i).GetTotalNumHs()*HYDROGEN for i in atoms)
        output.append((mass,frozenset(atoms)))
    return output


def annotate_reference(smiles,mzs,intensities,adduct,tolerance=.005):
    if adduct not in ('[M+H]+','[M-H]-') or len(mzs)!=len(intensities):
        return []
    carrier=PROTON if adduct=='[M+H]+' else -PROTON
    fragments=fragment_atoms(smiles)
    peaks=[]
    for mz,intensity in zip(mzs,intensities):
        assignments=set()
        for mass,atoms in fragments:
            if any(abs(float(mz)-(mass+carrier+h*HYDROGEN))<=tolerance for h in (-2,-1,0,1,2)):
                assignments.add(atoms)
        peaks.append(Peak(float(mz),float(intensity),tuple(sorted(assignments,key=lambda x:tuple(sorted(x))))))
    return peaks
