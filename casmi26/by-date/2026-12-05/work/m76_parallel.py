import json
from pathlib import Path
p=Path('casmi26_gold/m76_live_k0_backtest/notebook.ipynb')
n=json.loads(p.read_text(encoding='utf8'))
s=''.join(n['cells'][1]['source'])
a=s.index('seen_keys=set(panel.loc')
x=s.index("ext=_pf_mount('taeyangg4'",a)
y=s.index("ext_receipt=mask_extlib",x)
ext=s[x:y]
s=s[:x]+s[y:]
parallel="""import multiprocessing as mp
smiles_cols=[metadata.normalized_smiles, pq.read_table(ext_dir/'ext_meta.parquet',columns=['normalized_smiles'])['normalized_smiles'].to_pylist()]
unique=sorted(set(s for column in smiles_cols for s in column if isinstance(s,str)))
def canonical_worker(s):
    return canonical(s)
started_mapping=time.monotonic()
worker_count=min(4,len(os.sched_getaffinity(0)))
with mp.get_context('fork').Pool(worker_count) as workers:
    mapped=dict(zip(unique,workers.imap(canonical_worker,unique,chunksize=128)))
print(f'M76_CANONICAL_CACHE|structures={len(mapped)}|workers={worker_count}|secs={time.monotonic()-started_mapping:.2f}',flush=True)
canonical_fallback=canonical
def canonical(s):
    return mapped[s] if s in mapped else canonical_fallback(s)
"""
s=s[:a]+ext+parallel+s[a:]
s=s.replace("train_receipt=mask_parquet(train,art/'train.parquet'", "print('M76_MASK_STAGE|source=train',flush=True)\ntrain_receipt=mask_parquet(train,art/'train.parquet'")
s=s.replace("ext_receipt=mask_extlib", "print('M76_MASK_STAGE|source=extlib',flush=True)\next_receipt=mask_extlib")
s=s.replace("vt_receipt=mask_vt_pid", "print('M76_MASK_STAGE|source=vtpid',flush=True)\nvt_receipt=mask_vt_pid")
compile(s,'<parallel M76 preflight>','exec')
n['cells'][1]['source']=s
Path('work/m76_v3_candidate.ipynb').write_text(json.dumps(n,ensure_ascii=False,separators=(',',':')),encoding='utf8')
