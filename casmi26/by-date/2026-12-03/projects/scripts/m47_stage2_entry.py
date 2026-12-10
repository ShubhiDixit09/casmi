_start = time.monotonic()
ROOT = Path('/kaggle/input')
package = os.environ.get('M47_FEATURE_MOUNT','m47-oof-candidate-features')
tables = [p for p in ROOT.rglob('m47_candidates.parquet') if package in p.parts]
if len(tables)!=1:
    raise FileNotFoundError(f'path={ROOT}/{package} got={tables} expected=one m47_candidates.parquet')
TABLE = tables[0]
receipt_path = TABLE.with_name('m47_manifest.json')
receipt = json.loads(receipt_path.read_text())
expected = {
    'rdkit':'2026.03.3',
    'baseline':'0.512/M1',
    'blind':'matched-mass spectrum replacement',
    'grouping':'tautomer-canonical InChIKey14',
}
for key,value in expected.items():
    if receipt.get(key)!=value:
        raise ValueError(f'path={receipt_path}/{key} got={receipt.get(key)!r} expected={value!r}')
for mod in ('numpy','pandas','pyarrow','lightgbm','catboost','sklearn'):
    if importlib.util.find_spec(mod) is None:
        raise ImportError(f'path={mod} got=missing expected=installed')
wheel = [p for p in ROOT.rglob('rdkit-2026.3.3-*cp313*.whl') if 'rdkit-2026-3-3-wheel' in p.parts]
if len(wheel)!=1:
    raise FileNotFoundError(f'path={ROOT}/rdkit-2026-3-3-wheel got={wheel} expected=one cp313 wheel')
with wheel[0].open('rb') as stream:
    got = hashlib.file_digest(stream,'sha256').hexdigest()
if got!=RDKIT_SHA:
    raise ValueError(f'path={wheel[0]} got={got} expected={RDKIT_SHA}')
columns = set(pq.ParquetFile(TABLE).schema_arrow.names)
needed = set(REQUIRED_COLUMNS)
if needed-columns:
    raise ValueError(f'path={TABLE} got=missing {sorted(needed-columns)} expected=complete feature schema')
print(f'M47_STAGE2|PREFLIGHT_PASS|secs={time.monotonic()-_start:.2f}',flush=True)
