"""Run with competition and GNPS inputs attached in Kaggle."""
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

root = Path('/kaggle/input')
train = next(path for path in root.rglob('train.parquet')
             if 'enveda-casmi26-molecule-id-mass-spectra' in str(path).lower())
refs = next(path for path in root.rglob('ext_meta.parquet')
            if 'casmi26-extlib-gnps-full' in str(path))
source = pq.ParquetFile(train)
columns = source.schema_arrow.names
print('Train fields:', columns)
id_column = 'molecule_id' if 'molecule_id' in columns else 'inchikey14'
views = [name for name in columns
         if any(term in name.lower() for term in ('collision_energy', 'acquisition'))]
if 'collision_energy_ev' in views:
    views = ['collision_energy_ev']
cols = [id_column, 'adduct', 'precursor_mz', 'ms2_mzs',
        'ms2_normalized_intensities', *views]
reference = pq.read_table(refs, columns=['adduct', 'precursor_mz']).to_pandas()
reference['adduct'] = reference.adduct.str.strip().str.replace(' ', '', regex=False)
masses = {adduct: np.sort(group.precursor_mz.dropna().to_numpy())
          for adduct, group in reference.groupby('adduct')}
counts = Counter()
molecules = set()
observations = {}
for batch in source.iter_batches(batch_size=8192, columns=cols):
    for row in batch.to_pylist():
        mid = row[id_column]
        if mid is None:
            continue
        molecules.add(mid)
        prec = row['precursor_mz']
        if not prec or not np.isfinite(prec) or row['ms2_mzs'] is None or row['ms2_normalized_intensities'] is None:
            continue
        mz = np.asarray(row['ms2_mzs'], float)
        intensity = np.asarray(row['ms2_normalized_intensities'], float)
        good = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0)
        good &= (mz < prec - .02) & (intensity > 0)
        if good.sum() < 4:
            continue
        adduct = str(row['adduct']).strip().replace(' ', '')
        if adduct not in {'[M+H]+', '[M+Na]+', '[M+K]+', '[M+NH4]+', '[M-H]-', '[M+HCOO]-'}:
            continue
        library = masses.get(adduct)
        covered = bool(library is not None and
                       np.searchsorted(library, prec*(1-1e-5)) <
                       np.searchsorted(library, prec*(1+1e-5), side='right'))
        view = tuple(
            str(sorted({float(v) for v in row[key] if v is not None and np.isfinite(v)}))
            if isinstance(row[key], list) else str(row[key])
            for key in views if row[key] is not None and row[key] != []
        )
        if not view:
            continue
        order = np.argsort(mz[good])
        sig = (adduct, tuple(np.round(mz[good][order], 5)),
               tuple(np.round(intensity[good][order] / intensity[good].sum(), 6)))
        scans = observations.setdefault(mid, {})
        scans.setdefault(sig, (view, covered))

for scans in observations.values():
    available = {view for view, _ in scans.values()}
    compatible = {view for view, hit in scans.values() if hit}
    counts['two_distinct_views'] += len(available) >= 2
    counts['two_views_with_compatible_gnps_precursor'] += len(compatible) >= 2
print('Total labeled molecules:', len(molecules))
print('Candidate view fields:', views)
print('Coverage upper bound:', dict(counts))
