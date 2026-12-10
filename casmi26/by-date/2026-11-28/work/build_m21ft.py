import ast,json,textwrap
from pathlib import Path
g=Path('casmi26_gold');dest=g/'fiora_timstof_ft';dest.mkdir(exist_ok=True)
v5=json.loads((g/'m18_preflight/notebook.ipynb').read_bytes())['cells'][0]['source']
node=next(n.args[0] for n in ast.walk(ast.parse(v5)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='write_text')
boot=ast.literal_eval(node).split('predictor = FioraSpectrumPredictor',1)[0]
m09=(g/'scripts/m09.py').read_text();m07=(g/'scripts/m07_glacier.py').read_text()
prep=m07[m07.index("vt=next"):m07.index('def item(')].rstrip()
body=textwrap.dedent(m09[m09.index('    pmeta=pd.read_parquet'):m09.index('    def observation')])
body=body.replace('while active and time.monotonic()-started<215:','while active:')
body=body.replace('if len(rows[arm])==80:',"if len(rows[arm])==(21 if arm[0]=='NP' else 22):")
body=body.replace("ids=g.pool_row.to_numpy()","ids=g.pool_row.to_numpy()\n        if not np.isfinite(ids).all(): continue\n        ids=ids.astype(np.int64)")
body=body.replace("emit('COHORTS',*(f'{name}:{a}={len(rows[name,a])}' for name,a in arms),'external_overlap=unverified','VT=prior48_shortlist')",'')
body+='\nassert len(panel)==52, len(panel)\nassert all(len(rows[a])==(21 if a[0]=="NP" else 22) for a in arms)\nreturn {"NP_POS":rows["NP","[M+H]+"],"NP_NEG":rows["NP","[M-H]-"],"UNSEEN_PROXY_NEG":rows["UNSEEN_PROXY","[M-H]-"],"PANEL_NEG":panel}\n'
fixed=prep[prep.index('def zscore'):].strip()
prep=prep[:prep.index('def zscore')]
globals_code=m07[m07.index('parquet ='):m07.index('train=pd.read_parquet')]
entry='''\ncode=next(p for p in root.rglob('fpnet.py') if 'casmi26-v3-models' in p.parts)
sys.path.insert(0,str(code.parent.parent))
from casmi import chem,fpnet
'''+globals_code+'\n'+fixed+'\n\ndef build_cohorts():\n'+textwrap.indent(prep+'\n'+body,'    ')
sc=(g/'fiora/scoring.py').read_text()
s=boot+entry+'\n'+sc+'\n'+(g/'scripts/m21_ft.py').read_text()+'\nrun_full()\n'
compile(s,'m21_fiora_full','exec')
w='''import subprocess,sys
from pathlib import Path
p=Path('/tmp/m21_ft.py')
p.write_text('''+repr(s)+''')
with subprocess.Popen([sys.executable,'-u',str(p)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as job:
    last=[]
    for line in job.stdout:
        if line.startswith('M21|'): print(line.rstrip(),flush=True)
        elif line.strip(): last=(last+[line.strip()])[-4:]
    if job.wait(): print('M21|ERROR|'+'|'.join(last)[:380],flush=True)
'''
compile(w,'notebook','exec')
m=json.loads((g/'m18_preflight/kernel-metadata.json').read_bytes())
slug='casmi26-fiora-timstof-ft'
m.update(id='krishnaanchal/'+slug,title=slug)
m['dataset_sources']+=['dmitriigluzdov/casmi26-fold-safe-fpnet','dmitriigluzdov/casmi26-natural-product-panel-benchmark','ishankarnick/casmi26-vt0','ishankarnick/casmi26-vtlp']
(dest/'kernel-metadata.json').write_text(json.dumps(m))
(dest/'notebook.ipynb').write_text(json.dumps(dict(cells=[dict(cell_type='code',source=w,outputs=[],metadata={},execution_count=None)],metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),nbformat=4,nbformat_minor=4)))
print('FT notebook checked',len(w))

