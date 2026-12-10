from pathlib import Path
import json,ast,gzip,base64
d=Path('casmi26_gold/sub_s2_0512_stage2_reranker')
p=d/'notebook.ipynb'
n=json.loads(p.read_text())
for c in n['cells']:
 if c['cell_type']!='code':continue
 s=''.join(c['source'])
 if 'def n1_sdr():' in s:
    s=s.replace('    revised=[]','    revised=[]\n    neural_rows=[]',1)
    s=s.replace('            scored=dict(zip(labels,zip(z,v)))','''            scored=dict(zip(labels,zip(z,v)))
            neural_rows.extend(dict(query_id=q,smiles=sm,base_neural=float(a),v3=float(b))
                               for sm,(a,b) in scored.items())''')
    s=s.replace("    tmp=work/'n1_sdr.tmp'","    pd.DataFrame(neural_rows,columns=['query_id','smiles','base_neural','v3']).to_parquet(work/'s2_neural_raw.parquet',index=False)\n    tmp=work/'n1_sdr.tmp'")
 if '_m1_ns =' in s and '_m1_gzip' in s:
    for x in ast.walk(ast.parse(s)):
        if not isinstance(x,ast.Constant) or not isinstance(x.value,str) or len(x.value)<500:continue
        try:w=gzip.decompress(base64.b64decode(x.value)).decode()
        except (OSError,ValueError,UnicodeError):continue
        if 'def overlay(' not in w:continue
        marker='    changes, low, high, covered = {}, 0, 0, 0'
        if marker not in w:raise ValueError('H1N1 score hook missing')
        w=w.replace(marker,"    cache = WORK/'s2_h1n1_cosines.json'\n    cache.write_text(json.dumps({'ice':a,'glacier':b},allow_nan=True))\n"+marker)
        compile(w,'<h1n1>','exec')
        s=s.replace(x.value,base64.b64encode(gzip.compress(w.encode(),mtime=0)).decode())
        break
 compile(s,'<s2>', 'exec')
 c['source']=s
p.write_text(json.dumps(n))
(d/'INPUTS.md').write_text("""# S2 live wiring status

The draft captures existing neural scores in s2_neural_raw.parquet and existing, partial H1N1 cosine maps in s2_h1n1_cosines.json without rerunning the models. The inference consumer requires s2_live_candidate_scores.parquet, matching the full Fork 3 raw feature contract. Live H1N1 currently scores only eligible covered groups and returns cosine maps; these maps do not contain matched-peak counts. The exact FIORA raw feature and parent-consensus paths and final raw-table assembly remain pending. A CPU fixture exercises shared candidate alignment, transform parity and ten-model inference from verified Fork 3 raw rows. It does not validate live score production. The GPU smoke fails loudly if the final raw table is unavailable. Hidden reruns retain the N1 CSV on exceptions or after the 8.5 h limit.
""",encoding='utf8')
print('S2 capture hooks syntax PASS')
