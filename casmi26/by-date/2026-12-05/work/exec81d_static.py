import ast,base64,gzip,json,re,sys
from pathlib import Path
sys.path.insert(0,'casmi26_gold/m76_live_k0_backtest')
from shadow_input import redirect_embedded
p=Path('casmi26_gold/m76_live_k0_backtest/full_draft/notebook.ipynb')
n=json.loads(p.read_text(encoding='utf8'))
tree=ast.parse(n['cells'][2]['source'])
payloads={a.targets[0].id:json.loads(gzip.decompress(base64.b64decode(ast.literal_eval(a.value))))
          for a in tree.body if isinstance(a,ast.Assign) and isinstance(a.targets[0],ast.Name) and a.targets[0].id in ('UPSTREAM_PAYLOAD','REPLAY_PAYLOAD')}
for index,source in payloads['UPSTREAM_PAYLOAD']:
 redirect_embedded(source,f'upstream/{index}')
for arm,ss in payloads['REPLAY_PAYLOAD'].items():
 for i,s in enumerate(ss):redirect_embedded(s,f'{arm}/{i}')
p2=payloads['REPLAY_PAYLOAD']['P2_a050'][-1]
match=re.search(r"S2_RUNNER=.*?b64decode\(('.*?')\)\)",p2)
assert match
w=gzip.decompress(base64.b64decode(ast.literal_eval(match[1]))).decode()
assert w.count('scores=1/(np.arange(len(z))+1)+.50*z')==1
print('M76_UPSTREAM_REPLAY_EMBEDDED_COMPILE_PASS',len(payloads['UPSTREAM_PAYLOAD']),len(payloads['REPLAY_PAYLOAD']))

