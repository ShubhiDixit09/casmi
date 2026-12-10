import ast, json, hashlib
from pathlib import Path
p=Path('casmi26_gold/sub_s2_0512_stage2_reranker/notebook.ipynb')
n=json.loads(p.read_text(encoding='utf-8'))
s=''.join(n['cells'][53]['source'])
worker=Path('work/exec67_s2_literal_153.py').read_text(encoding='utf-8')
pair=Path('work/exec67_PAIR_SOURCE.py').read_text(encoding='utf-8').replace('return 0.,0.','return 0.,0.,0').replace('float(keep.sum()/len(qm))','float(keep.sum()/len(qm)),int(keep.sum())')
patch=worker.replace('def score(s,r):\n    mo=[]',pair+'\n\ndef score(s,r):\n    mo=[]\n    raw=[]').replace("mo.append(score_pair((r['mz'],r['it']),p)[0])","mo.append(score_pair((r['mz'],r['it']),p)[0])\n            raw.append(pair_score(r['mz'],r['it'],p[0],p[1]))").replace('    return float(np.mean(mo)) if mo else None','    if not raw:\n        return None, dict(covered=False, cosine=None, ratio=None, matches=None)\n    cosine,ratio,matches=map(float,np.mean(raw,axis=0))\n    return float(np.mean(mo)), dict(covered=True, cosine=cosine, ratio=ratio, matches=matches)').replace('values={}','values={}\nraw_values={}').replace("        seq=[]","        seq=[]\n        detail={}").replace("            seq.append(score(s,row['spec']))","            old,raw=score(s,row['spec'])\n            seq.append(old)\n            detail[s]=raw").replace('            values[mid]=seq','            values[mid]=seq\n            raw_values[mid]=detail').replace('dict(scores=values,skipped=','dict(scores=values,raw_scores=raw_values,skipped=')
compile(patch,'fiora_worker','exec')
targets=[a for a in ast.walk(ast.parse(s)) if isinstance(a,ast.Constant) and a.value==worker]
if len(targets)!=1 or patch==worker:
    raise ValueError('Expected one FIORA worker literal')
a=targets[0]
lines=s.splitlines(keepends=True)
i=a.lineno-1
line=lines[i].encode()
if a.end_lineno!=a.lineno:
    raise ValueError('Expected one line literal')
lines[i]=(line[:a.col_offset]+repr(patch).encode()+line[a.end_col_offset:]).decode()
s=''.join(lines)
compile(s,'s2_vt_cell','exec')
n['cells'][53]['source']=s.splitlines(keepends=True)
p.write_text(json.dumps(n,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
print('FIORA_RAW_CAPTURE_COMPILE_PASS')
