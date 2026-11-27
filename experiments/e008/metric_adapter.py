from functools import lru_cache
from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize

if rdBase.rdkitVersion != '2026.03.3':
    raise RuntimeError('Use the official competition wheel, RDKit 2026.03.3')
canonicalizer = rdMolStandardize.TautomerEnumerator()


@lru_cache(maxsize=200000)
def identity(smiles):
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToInchiKey(canonicalizer.Canonicalize(mol))[:14] or None
    except (ValueError, TypeError, RuntimeError):
        return None
