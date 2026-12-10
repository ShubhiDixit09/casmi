import json
from pathlib import Path
p=Path('casmi26_gold/exec67_s2_live_cpu/notebook.ipynb')
n=json.loads(p.read_text(encoding='utf8'))
s=''.join(n['cells'][1]['source'])
start='def producer():'
selector="""def select_cpu_query_pairs(reference_path):
    import pandas as pd
    ref = pd.read_parquet(reference_path, columns=['query_id','smiles','formula','fragment_sign','is_np_vt15'])
    ref = ref[ref.is_np_vt15.eq(True)].dropna(subset=['formula'])
    positive = ref[ref.fragment_sign.eq(1)].copy()
    positive['formula_key'] = positive.formula.map(tuple)
    sizes = positive.groupby(['query_id','formula_key']).smiles.nunique()
    positives = sorted(set(sizes[sizes.ge(2)].index.get_level_values('query_id')))
    negatives = sorted(set(ref.loc[ref.fragment_sign.eq(-1),'query_id']))
    pair = next(((pos,neg) for pos in positives for neg in negatives if pos != neg), None)
    if pair is None:
        raise ValueError('Expected distinct NP positive same-formula and negative queries')
    return {pair[0]:'[M+H]+', pair[1]:'[M-H]-'}


"""
if s.count(start)!=1 or s.count('keys=set(COHORT_KEYS)')!=1 or 'time.monotonic()+350' not in s:
 raise ValueError('Unexpected CPU notebook layout')
s=s.replace(start,selector+start,1).replace('time.monotonic()+350','time.monotonic()+1200',1)
base="""    cpu_pairs = select_cpu_query_pairs(reference)
    keys=set(cpu_pairs)
    print(f'SUBS2_CPU_SCOPE|queries={len(keys)}|cap={MAX_CANDS_SMOKE}',flush=True)"""
s=s.replace('    keys=set(COHORT_KEYS)',base,1)
needle="    groups={k:g for k,g in q.groupby('inchikey14')}"
s=s.replace(needle,"    q=q[q['inchikey14'].map(cpu_pairs).eq(q['adduct'])]\n"+needle,1)
compile(s,'bounded CPU diagnostic','exec')
n['cells'][1]['source']=s.splitlines(keepends=True)
p.write_text(json.dumps(n,ensure_ascii=False)+'\n',encoding='utf8')
print('CPU_TWO_QUERY_FIRST_SYNTAX_PASS')
