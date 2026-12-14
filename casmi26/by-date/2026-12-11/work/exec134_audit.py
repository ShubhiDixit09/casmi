import ast,base64,collections,difflib,json,re,zlib
from pathlib import Path
w=Path('work')
def nb(p):return json.loads(next(p.glob('*.ipynb')).read_text(encoding='utf8'))
def cells(n):return [''.join(c['source']) for c in n['cells']]
def fusion(n):
    s=cells(n)[32]
    blob=next(ast.literal_eval(a.value) for a in ast.parse(s).body if isinstance(a,ast.Assign) and getattr(a.targets[0],'id',None)=='_Q1_FUSION_Z')
    return zlib.decompress(base64.b64decode(blob)).decode().splitlines(True)
q4=nb(w/'exec126-q4-remote')
v1=nb(w/'exec132-remote')
v2=nb(w/'exec134-q5v2-audit/v2')
for tag,a,b in [('q4',q4,v2),('v1',v1,v2)]:
    diff=''.join(difflib.unified_diff(fusion(a),fusion(b),fromfile=tag,tofile='q5-v2'))
    (w/f'exec134-q5v2-audit/{tag}-vs-v2.diff').write_text(diff,encoding='utf8')
    ma=json.loads(next((w/('exec126-q4-remote' if tag=='q4' else 'exec132-remote')).glob('kernel-metadata.json')).read_text())
    mb=json.loads((w/'exec134-q5v2-audit/v2/kernel-metadata.json').read_text())
    print(tag,'changed cells',[i for i,(a,b) in enumerate(zip(cells(a),cells(b))) if a!=b], 'mount diffs',[(k,set(ma[k])^set(mb[k])) for k in ['dataset_sources','kernel_sources','competition_sources'] if set(ma[k])!=set(mb[k])])
    print('\n'.join(diff.splitlines()[:105]))
for f in [w/'exec134-q5v2-audit/v2/q5v2.log']:
    raw=f.read_text(encoding='utf-8-sig')
    print('V2 LOG BYTES',len(raw),'V1_LOG_MATCH',raw==(w/'exec133-q5-v1.log').read_text(encoding='utf-8-sig'))
    for e in json.loads(raw) if raw.strip().startswith('[') else []:
        if re.search('SUBQ5|n_v10_scored|Traceback|AssertionError|sample_order_match',e['data']): print(e['data'].strip()[:1700])
def show(nb):
    for i,s in enumerate(cells(nb)):
        matches=[l[:300] for l in s.splitlines() if len(l)<900 and re.search('analog_ranker3|lotus|neon17|neon-3neural|^.*strat.{0,22}0\.825|c2a|tail.{0,7}keep1',l,re.I)]
        if matches: print(f'cell {i}:',' | '.join(matches[:5]))
show(nb(w/'exec134-silver-audit'))
s=''.join(cells(nb(w/'exec131-remote'))[0])
for f in ast.walk(ast.parse(s)):
    if isinstance(f,ast.FunctionDef):
        match={n.id for n in ast.walk(f) if isinstance(n,ast.Name)} & {'_q3_stack','logsumexp','pooling'}
        if match and f.name!='lab':print('STALE?',f.name,f.lineno,f.end_lineno,match)

