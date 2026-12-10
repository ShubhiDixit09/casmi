import ast,json
from pathlib import Path
d=Path('casmi26_gold/m76_live_k0_backtest')
p=d/'panel_adapter.py'
src=p.read_text(encoding='utf-8-sig')
tree=ast.parse(src)
fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='make_formula_mask_key')
old=ast.get_source_segment(src,fn)
new="""def make_formula_mask_key(holdout_smiles, seen_smiles, parse, formula, canonicalize):
    from functools import lru_cache
    refs = [parse(s) for s in sorted(set(holdout_smiles))]
    if not refs or any(mol is None for mol in refs):
        raise ValueError('Cannot establish verified formula mask references')
    formulas = {formula(mol) for mol in refs}
    seen = {s: canonicalize(s) for s in set(seen_smiles)}

    @lru_cache(maxsize=None)
    def partition(s):
        mol = parse(s)
        if mol is None:
            return None, False
        return True, formula(mol) in formulas

    @lru_cache(maxsize=None)
    def mask_key(s):
        if s in seen:
            return seen[s]
        parsed, matches = partition(s)
        if not parsed:
            return None
        return canonicalize(s) if matches else 'OUTSIDE_MASK_FORMULA'

    return mask_key, formulas, partition
"""
src=src.replace(old,new)
src=src.replace("    keys = [canonicalize(s) if isinstance(s,str) else None\n            for s in meta['normalized_smiles'].to_pylist()]","    structures = meta['normalized_smiles'].to_pylist()\n    by_smiles = {s: canonicalize(s) for s in dict.fromkeys(structures) if isinstance(s,str)}\n    keys = [by_smiles.get(s) for s in structures]")
compile(src,str(p),'exec')
p.write_text(src,encoding='utf8')
f=d/'notebook.ipynb'
n=json.loads(f.read_text(encoding='utf8'))
s=''.join(n['cells'][1]['source']).replace(old,new)
s=s.replace('mask_key,n_formulas,n_heavy=make_formula_mask_key','mask_key,holdout_formulas,formula_partition=make_formula_mask_key').replace('formulas_including_seen={n_formulas}|heavy_signatures={n_heavy}','formulas={len(holdout_formulas)}')
s=s.replace("print('M76_MASK_STAGE|source=", "mask_started=time.monotonic()\nprint('M76_MASK_STAGE|source=",1)
for stage in ('train','extlib','vtpid'):
 s=s.replace(f"print('M76_MASK_STAGE|source={stage}',flush=True)",f"{stage}_start=time.monotonic()\nprint('M76_MASK_STAGE|source={stage}',flush=True)",1)
s=s.replace("ext=_pf_mount('taeyangg4'", "train_s=time.monotonic()-train_start\next=_pf_mount('taeyangg4'",1)
s=s.replace("pid_file=_pf_file", """extlib_s=time.monotonic()-extlib_start
ext_structures={v for v in pq.read_table(ext_dir/'ext_meta.parquet',columns=['normalized_smiles'])['normalized_smiles'].to_pylist() if isinstance(v,str)}
ext_matched=sum(formula_partition(v)[1] for v in ext_structures)
pid_file=_pf_file""",1)
s=s.replace("if any(x['overlap']", """vtpid_s=time.monotonic()-vtpid_start
print(f'M76_MASK_TIMING|train_s={train_s:.2f}|extlib_s={extlib_s:.2f}|vtpid_s={vtpid_s:.2f}|extlib_unique={len(ext_structures)}|extlib_formula_matched={ext_matched}|total_s={time.monotonic()-mask_started:.2f}',flush=True)
if any(x['overlap']""",1)
probe="""import ast
if PREFLIGHT_ONLY:
    found = False
    for file in sorted(Path('/kaggle/input').rglob('gl_fuse.py')):
        source = file.read_text(encoding='utf8')
        for node in ast.parse(source).body:
            if isinstance(node,ast.FunctionDef) and node.name=='rerank_multi':
                found = True
                print(f'M76_GLFUSE_SRC|file={file}',flush=True)
                for line in ast.get_source_segment(source,node).splitlines():
                    print('M76_GLFUSE_SRC|'+line,flush=True)
    if not found:print('M76_GLFUSE_SRC|NOT_FOUND',flush=True)
"""
# Use the same exact source for both upload and local module.
s=s.replace("    keys = [canonicalize(s) if isinstance(s,str) else None\n            for s in meta['normalized_smiles'].to_pylist()]","    structures = meta['normalized_smiles'].to_pylist()\n    by_smiles = {s: canonicalize(s) for s in dict.fromkeys(structures) if isinstance(s,str)}\n    keys = [by_smiles.get(s) for s in structures]")
s=s.replace('start=time.monotonic()\ndef timeout',probe+'\nstart=time.monotonic()\ndef timeout',1)
assert 'holdout_formulas,formula_partition' in s and s.count('def make_formula_mask_key(')==1
compile(s,'M76 v5','exec')
n['cells'][1]['source']=s
f.write_text(json.dumps(n,ensure_ascii=False,separators=(',',':')),encoding='utf8')
