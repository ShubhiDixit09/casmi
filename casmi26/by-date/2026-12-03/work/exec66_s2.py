from pathlib import Path
import json,hashlib,re
d=Path('casmi26_gold/sub_s2_0512_stage2_reranker')
p=d/'stage2_raw_collector.py'
s=p.read_text(encoding='utf-8-sig')
s+='''
def assemble_live_raw(candidates, channels):
    """Join live raw channels on exact query and structure keys, preserving missing scores."""
    keys=['query_id','smiles']
    expected={
        'neural':('base_neural','v3'),
        'ice':('ice_cos','ice_match'),
        'glacier':('glacier_cos','glacier_match'),
        'fiora':('fiora_cos','fiora_match'),
        'parent':('vt_pid_cos','vt_pid_matches'),
    }
    out=candidates.copy()
    if out.duplicated(keys).any():
        raise ValueError('Duplicate live candidate identities')
    for name, cols in expected.items():
        if name not in channels:
            raise ValueError(f'Live channel unavailable: {name}')
        table=channels[name]
        if set(keys+list(cols))-set(table):
            raise ValueError(f'Live channel {name} lacks required raw columns')
        if set(cols)&set(out):
            raise ValueError(f'Live channel {name} repeats raw columns')
        out=out.merge(table[keys+list(cols)],on=keys,how='left',validate='one_to_one',sort=False)
        if len(cols)==2 and name in {'ice','glacier','fiora','parent'}:
            a,b=(out[k].notna() for k in cols)
            if (a!=b).any():
                raise ValueError(f'Partial cosine/match pair from live channel {name}')
    if out.loc[out.fragment_sign.gt(0),['fiora_cos','fiora_match']].notna().any().any():
        raise ValueError('Positive FIORA raw feature contamination')
    if set(RAW)-set(out):
        raise ValueError(f'Incomplete live raw schema: {sorted(set(RAW)-set(out))}')
    return out
'''
compile(s,'<collector>','exec')
p.write_text(s,encoding='utf8')
p=d/'notebook.ipynb';n=json.loads(p.read_text())
pref=''.join(n['cells'][0]['source'])
pin=re.search(r"FROZEN_B64 = '([^']+)'",pref)[1]
if hashlib.sha256(pin.encode()).hexdigest()!='2a0cb5f621e46dd060d3035f8468166cdb4212d104abbf83d0dc7610511e83c3':raise ValueError('Frozen hash mismatch')
for c in n['cells']:
    if c['cell_type']!='code':continue
    txt=''.join(c['source'])
    if 'def s2_live_apply():' in txt:
        body=txt[txt.index('def s2_live_apply():'):]
        body=body.replace("    frame=pd.read_parquet(raw)\n    groups=", "    frame=pd.read_parquet(raw)\n    evidence=pd.read_parquet(work/'frozen_candidate_evidence.parquet',columns=['molecule_id','library_max'])\n    high=set(evidence.groupby(evidence.molecule_id.astype(str)).library_max.max().loc[lambda v:v>=.90].index)\n    groups=")
        body=body.replace("        pool=value.split(';')","        if q in high:\n            revised.append(value)\n            continue\n        pool=value.split(';')")
        txt=s+'\n'+body
        c['source']=txt
    compile(txt,'<s2>','exec')
p.write_text(json.dumps(n),encoding='utf8')
print('S2 shared assembly, high-library preservation and frozen hash syntax PASS')
