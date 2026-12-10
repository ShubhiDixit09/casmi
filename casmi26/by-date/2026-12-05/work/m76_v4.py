import json
from pathlib import Path
p=Path('casmi26_gold/m76_live_k0_backtest/notebook.ipynb')
n=json.loads(p.read_text(encoding='utf8'))
s=''.join(n['cells'][1]['source'])
needle="held=multi[multi.inchikey14.isin(hold)].copy()"
patch="""raw_hold=hold
crosswalk=pd.read_parquet(pool_dir/'train_structs.parquet',columns=['inchikey14','key'])
raw_to_key=crosswalk.set_index('inchikey14').key.to_dict()
if not raw_hold<=raw_to_key.keys():
    raise ValueError(f'Holdout crosswalk missing {len(raw_hold-raw_to_key.keys())} raw keys')
hold={raw_to_key[k] for k in raw_hold}
np_keys={raw_to_key[k] for k in np_keys}
if len(hold)!=750 or any(not isinstance(k,str) or len(k)!=14 for k in hold):
    raise ValueError(f'Expected 750 distinct canonical holdout keys, got {len(hold)}')
held=multi[multi.inchikey14.isin(raw_hold)].copy()"""
s=s.replace(needle,patch,1)
s=s.replace('seen=multi[~multi.inchikey14.isin(hold)]','seen=multi[~multi.inchikey14.map(raw_to_key).isin(hold)]',1)
s=s.replace('raw_ref=metadata.loc[metadata.inchikey14.isin(hold)','raw_ref=metadata.loc[metadata.inchikey14.map(raw_to_key).isin(hold)',1)
s=s.replace("    print(f'M76_FORMULA_REFERENCE_INCOMPLETE|resolved={len(hold_refs)}|expected=750|fallback=full_canonical',flush=True)\n    mask_key=canonical","    raise ValueError(f'M76_FORMULA_REFERENCE_INCOMPLETE|resolved={len(hold_refs)}|expected=750')",1)
compile(s,'M76 v4','exec')
n['cells'][1]['source']=s
p.write_text(json.dumps(n,ensure_ascii=False,separators=(',',':')),encoding='utf8')
