from pathlib import Path
import json
r=Path('casmi26_gold')
d=r/'multispectrum_reserve';base=r/'multispectrum_consensus'
s=(base/'study.py').read_text().replace("fresh.sort_values('draw').head(512)","fresh.sort_values('draw').iloc[512:1024]")
i=s.index('records=[]')
s=s[:i]+"""donors={}
for identity,specs_for_key in queries.items():
    for spec in specs_for_key:
        donors.setdefault(spec['adduct'],[]).append((spec['mass'],identity,spec['index']))
for values in donors.values():
    values.sort()
def blinded(specs,identity):
    chosen=[]
    for spec in specs:
        choices=donors[spec['adduct']]
        other=min((v for v in choices if v[1]!=identity),key=lambda v:abs(v[0]-spec['mass']),default=None)
        if other is None:return None
        chosen.append(other[2])
    return z[chosen]
"""+s[i:]
s=s.replace('    def rr(pool):',"""    blind_vectors=blinded(specs,row.inchikey14) if specs else None
    blind_pool=None
    if blind_vectors is not None:
        _,bc=rank_query(specs,blind_vectors,mass,keys,packed,len(bits))
        blind_pool=reserve(a,bc)
    b=reserve(a,b)
    if b[:min(20,len(a))]!=a[:20]:raise ValueError('Top 20 moved')
    def rr(pool):""").replace('consensus=rr(b)))','consensus=rr(b),blind=rr(blind_pool) if blind_pool is not None else np.nan))')
s=s.replace('for label,g in',"""paired=f.dropna(subset=['blind'])
print(f'RESERVE|blind_pairs={len(paired)}|real={paired.consensus.mean():.6f}|blind={paired.blind.mean():.6f}',flush=True)
for label,g in""")
nb=json.loads((base/'notebook.ipynb').read_text())
code=(base/'rank.py').read_text()+'\n'+(d/'reserve.py').read_text()+'\n'+s
compile(code,'reserve','exec')
nb['cells'][0]['source']=code.splitlines(True)
(d/'notebook.ipynb').write_text(json.dumps(nb))
m=json.loads((base/'kernel-metadata.json').read_text());slug='casmi26-multispectrum-reserve'
m.update(id='krishnaanchal/'+slug,title=slug)
(d/'kernel-metadata.json').write_text(json.dumps(m))
