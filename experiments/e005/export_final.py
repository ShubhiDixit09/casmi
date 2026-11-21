"""Export final-writer candidate evidence after FR/P5 by official metric key."""
import hashlib
from pathlib import Path
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize


def export_final(submission, evidence_paths, processed_ids, output):
    if rdBase.rdkitVersion != '2026.03.3':
        raise RuntimeError('Official RDKit 2026.03.3 is required')
    taut = rdMolStandardize.TautomerEnumerator()
    memo = {}

    def identity(smiles):
        if smiles not in memo:
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None:
                raise ValueError('Unparseable final candidate')
            Chem.RemoveStereochemistry(molecule)
            memo[smiles] = Chem.MolToInchiKey(taut.Canonicalize(molecule))[:14]
        return memo[smiles]

    submission = Path(submission)
    original = submission.read_bytes()
    frame = pd.read_csv(submission, dtype=str, keep_default_na=False)
    if list(frame.columns) != ['molecule_id', 'smiles'] or not frame.molecule_id.is_unique:
        raise ValueError('Invalid final writer schema or IDs')
    if set(frame.molecule_id) != set(processed_ids):
        raise ValueError('Final writer contains unprocessed or missing IDs')
    rows = []
    for mid, smiles in frame.itertuples(index=False):
        candidates = smiles.split(';')
        if not 1 <= len(candidates) <= 25:
            raise ValueError('Invalid ranked list size')
        for rank, candidate in enumerate(candidates, 1):
            rows.append(dict(molecule_id=mid, smiles=candidate,
                             metric_key=identity(candidate), final_rank=rank))
    result = pd.DataFrame(rows)
    if result.duplicated(['molecule_id', 'metric_key']).any():
        raise ValueError('Duplicate official identity in final ranking')
    for source, path in evidence_paths.items():
        evidence = pd.read_parquet(path)
        if not {'molecule_id', 'smiles'} <= set(evidence):
            raise ValueError('Evidence requires molecule ID and structure')
        evidence['molecule_id'] = evidence.molecule_id.astype(str)
        evidence['metric_key'] = evidence.smiles.map(identity)
        keys = ['molecule_id', 'metric_key']
        # Ambiguous equivalent rows require an explicit upstream aggregation rule.
        if evidence.duplicated(keys).any():
            raise ValueError(f'{source}: ambiguous canonical evidence rows')
        evidence = evidence.drop(columns='smiles')
        evidence = evidence.rename(columns={c: source + '__' + c for c in evidence if c not in keys})
        result = result.merge(evidence, on=keys, how='left', validate='one_to_one', sort=False)
    result = result.sort_values(['molecule_id', 'final_rank'], kind='stable')
    result.to_parquet(output, index=False)
    if submission.read_bytes() != original:
        raise RuntimeError('Observation changed baseline submission')
    return dict(rows=len(result), molecules=len(frame),
                final_submission_sha256=hashlib.sha256(original).hexdigest(),
                coverage={c: int(result[c].notna().sum()) for c in result},
                rdkit=rdBase.rdkitVersion)
