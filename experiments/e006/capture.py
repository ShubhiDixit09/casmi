"""Strict capture of the final CASMI writer; never substitutes missing predictions."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import pandas as pd
import rdkit
from rdkit import Chem
from rdkit.Chem import inchi
from rdkit.Chem.MolStandardize import rdMolStandardize


@lru_cache(maxsize=100000)
def identity(smiles):
    if rdkit.__version__ != '2026.03.3':
        raise RuntimeError('Official metric requires RDKit 2026.03.3')
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError('Invalid prediction SMILES')
    canonical = rdMolStandardize.TautomerEnumerator().Canonicalize(molecule)
    key = inchi.MolToInchiKey(canonical)
    if not key:
        raise ValueError('InChI conversion failed')
    return key.split('-')[0]


def capture(submission, expected_ids, out):
    frame = pd.read_csv(submission, dtype=str, keep_default_na=False)
    expected = list(map(str, expected_ids))
    if len(expected) != len(set(expected)):
        raise ValueError('Duplicate expected IDs')
    if list(frame.columns) != ['molecule_id', 'smiles'] or frame.molecule_id.duplicated().any():
        raise ValueError('Invalid submission schema or duplicate IDs')
    if set(frame.molecule_id) != set(expected):
        raise ValueError('Submission ID coverage mismatch')
    records = []
    for row in frame.itertuples(index=False):
        guesses = row.smiles.split(';')
        if not 1 <= len(guesses) <= 25 or not all(guesses):
            raise ValueError('Invalid prediction width or empty guess')
        keys = [identity(s) for s in guesses]
        # Retain the actual slot positions for faithful baseline scoring.
        records.append(dict(molecule_id=row.molecule_id, smiles=guesses,
                            ordered_keys=keys, duplicate_keys=len(keys)-len(set(keys))))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'final_candidates.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    receipt = dict(molecules=len(records), rdkit=rdkit.__version__,
                   duplicate_rows=sum(bool(r['duplicate_keys']) for r in records),
                   submission_sha256=hashlib.sha256(Path(submission).read_bytes()).hexdigest())
    (out / 'capture_receipt.json').write_text(json.dumps(receipt, indent=2))
    return receipt
