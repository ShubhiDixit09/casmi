"""E004 neutral-mass guard. Called before E002 mutates its candidate list."""
import math
from functools import lru_cache

from rdkit import Chem
from rdkit.Chem import Descriptors

VERSION = "e004-1"
PROTON = 1.007276
WATER = 18.010565
# (signed charge, molecule count, signed ionic mass increment in Da).
# Unknown spellings are deliberately ineligible. No polarity-based fallback.
ADDUCTS = {
    "[M+H]+": (1, 1, PROTON),
    "[M-H]-": (-1, 1, -PROTON),
    "[M+Na]+": (1, 1, 22.989218),
    "[M+K]+": (1, 1, 38.963158),
    "[M+NH4]+": (1, 1, 18.033823),
    "[M+HCOO]-": (-1, 1, 44.998201),
    "[M-H2O+H]+": (1, 1, PROTON - WATER),
    "[M-2H2O+H]+": (1, 1, PROTON - 2 * WATER),
    "[M-H2O-H]-": (-1, 1, -PROTON - WATER),
}


def neutral_view(scan):
    """Return an inferred neutral mass and tolerance, or None."""
    spec = ADDUCTS.get(str(scan.get("adduct", "")).strip())
    if spec is None:
        return None
    charge, count, delta = spec
    try:
        precursor = float(scan["prec"])
    except (KeyError, TypeError, ValueError):
        return None
    if not math.isfinite(precursor) or precursor <= 0:
        return None
    if scan.get("mode") not in (None, 1 if charge > 0 else -1):
        return None
    mass = (abs(charge) * precursor - delta) / count
    if mass <= 0:
        return None
    return mass, mass * 50e-6 + 0.005


@lru_cache(maxsize=10000)
def neutral_candidate(smiles):
    """Mass of a single, neutral, chemically parseable original structure."""
    if not isinstance(smiles, str) or "." in smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or any(atom.GetFormalCharge() for atom in mol.GetAtoms()):
        return None
    mass = Descriptors.ExactMolWt(mol)
    return mass if math.isfinite(mass) and mass > 0 else None


def decision(smiles, scans, winner_scan, enabled=True):
    """Return veto and a replayable audit. A veto prevents the whole insertion."""
    audit = {"version": VERSION, "smiles": smiles, "veto": False}
    if not enabled:
        return False, dict(audit, reason="disabled")
    if neutral_view(winner_scan) is None:
        return False, dict(audit, reason="winning_scan_uninterpretable")
    mass = neutral_candidate(smiles)
    if mass is None:
        return False, dict(audit, reason="candidate_chemistry_ambiguous")
    views = [view for scan in scans if (view := neutral_view(scan)) is not None]
    if not views:
        return False, dict(audit, reason="no_reliable_view")
    audit.update(candidate_mass=mass, neutral_views=views)
    if max(m - t for m, t in views) > min(m + t for m, t in views):
        return False, dict(audit, reason="conflicting_neutral_views")
    if any(abs(mass - m) <= t for m, t in views):
        return False, dict(audit, reason="compatible")
    return True, dict(audit, veto=True, reason="incompatible_with_all_reliable_views")
