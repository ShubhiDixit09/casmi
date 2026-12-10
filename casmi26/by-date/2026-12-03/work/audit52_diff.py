import ast, collections, difflib, hashlib, json, re, tokenize, io
from pathlib import Path
root=Path('casmi26_gold/audit_0520_refresh')
inv=json.loads((root/'inventory.json').read_text())
def canonical(s):
    try:return ast.dump(ast.parse(s),include_attributes=False)
    except SyntaxError:
        try:return ' '.join(t.string for t in tokenize.generate_tokens(io.StringIO(s).readline) if t.type not in (tokenize.COMMENT,tokenize.NL,tokenize.NEWLINE))
        except (tokenize.TokenError,IndentationError): return s
def hash_(s):return hashlib.sha256(canonical(s).encode()).hexdigest()
def files(d):return {p.stem:p.read_text(encoding='utf8') for p in d.glob('cell*.txt') if re.fullmatch(r'cell\d+',p.stem)}
data={d.name:files(d) for d in (root/'expanded').iterdir()}
base=next(d for d in data if d.startswith('kozykappa__') and '-nlc-' not in d)
hashes={d:{k:hash_(s) for k,s in cs.items()} for d,cs in data.items()}
family_count=collections.defaultdict(list)
for d,hs in hashes.items():family_count[tuple(hs.values())].append(d)
for key,names in family_count.items():
 if len(names)>1: print('EXACT', ' | '.join(names))
out=[]
for d,hs in hashes.items():
 neighbors=[]
 for b,bs in hashes.items():
  if b==d:continue
  sm=difflib.SequenceMatcher(a=list(bs.values()),b=list(hs.values()),autojunk=False)
  neighbors.append((sm.ratio(),b))
 _,neighbor=max(neighbors)
 ref=base if d!=base else neighbor
 matcher=difflib.SequenceMatcher(a=list(hashes[ref].values()),b=list(hs.values()),autojunk=False)
 changed=[]
 for tag,i,j,k,l in matcher.get_opcodes():
  if tag!='equal':
   changed.append((tag,list(hashes[ref])[i:j],list(hs)[k:l]))
 print(d, 'base=',sum(b.size for b in matcher.get_matching_blocks()),'near=',neighbor,round(max(neighbors)[0],2),'diff=',changed)
 for c,s in data[d].items():
  for l in s.splitlines():
   if len(l)<240 and not l.lstrip().startswith('#') and re.search(r'(?i)^\s*(?:[A-Z_0-9]*(?:OVERLAY|NLC|TOPK|H1N1|ANALOG|CONSENSUS|RANK1|NPX|SDR|APRIOR|FORMULA|SOVEREIGN|EXTLIB)[A-Z_0-9]*\s*=|(?:apply_|run_|main\()[a-zA-Z_]*(?:overlay|nlc|analog|rank|ice))',l):
    out.append((d,c,l.strip()))
(root/'config_extract.txt').write_text('\n'.join(' | '.join(x) for x in out),encoding='utf8')
