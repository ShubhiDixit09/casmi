import ast,json,hashlib
from pathlib import Path
src=Path('casmi26_gold/m76_live_k0_backtest/full_draft')
d=Path('casmi26_gold/m76_micro_probe_gpu')
d.mkdir(exist_ok=True)
n=json.loads((src/'notebook.ipynb').read_text(encoding='utf8'))
m=json.loads((src/'kernel-metadata.json').read_text())
s=[''.join(c['source']) for c in n['cells']]
boot=r"""
import os,signal,subprocess,time,traceback
PROBE_T0=time.monotonic()
probe_cell='bootstrap'
probe_children=[]
os.environ['PYTHONUNBUFFERED']='1'
native_popen=subprocess.Popen
class ProbePopen(native_popen):
    def __init__(self,*args,**kwargs):
        kwargs['start_new_session']=True
        super().__init__(*args,**kwargs)
        probe_children.append(self)
subprocess.Popen=ProbePopen
def probe_watchdog(signum,frame):
    print(f'M76_PROBE|watchdog=1500|current={probe_cell}',flush=True)
    traceback.print_stack(frame)
    for child in reversed(probe_children):
        try:os.killpg(child.pid,signal.SIGKILL)
        except ProcessLookupError:pass
    raise SystemExit(0)
signal.signal(signal.SIGALRM,probe_watchdog)
signal.alarm(1500)
"""
s[0]=boot+'\n'+s[0]
s[1]=s[1].replace('signal.signal(signal.SIGALRM,timeout)\nsignal.alarm(1200)','probe_cell="masking"').replace('signal.alarm(0)','')
needle='overrides={ (comp/name)'
at=s[1].index(needle)
s[1]=s[1][:at]+r"""
probe_truth=pd.read_parquet(art/'ground_truth.parquet')
probe_ids=[]
for prefix in ('Regime_A_', 'Regime_B_', 'Regime_C_'):
    rows=probe_truth[probe_truth.regime.str.startswith(prefix)]
    if prefix=='Regime_C_':
        rows=rows.groupby('regime',sort=False).head(2)
    probe_ids.extend(rows.query_id.head(4))
if len(set(probe_ids))!=12:raise ValueError('Incorrect probe slice')
file=art/'test.parquet'
table=pq.read_table(file,filters=[('molecule_id','in',probe_ids)])
pq.write_table(table,file.with_suffix('.partial'))
file.with_suffix('.partial').replace(file)
sample=pd.read_csv(art/'sample_submission.csv',dtype=str,keep_default_na=False)
sample[sample.molecule_id.isin(probe_ids)].to_csv(art/'sample_submission.csv',index=False)
probe_truth[probe_truth.query_id.isin(probe_ids)].to_parquet(art/'ground_truth.parquet',index=False)
print('M76_PROBE|panel=12|A=4|B=4|C=4',flush=True)
"""+s[1][at:]
s[1]=s[1].replace("if len(expected)!=250 or len(set(expected))!=250:","if len(expected)!=12 or len(set(expected))!=12:")
s[2]=s[2].replace("    exec(compile(redirect_embedded(src,name),name,'exec'),scope)", """    global probe_cell
    probe_cell=name
    t=time.monotonic()
    print(f'M76_PROBE|cell={name}|start={t-PROBE_T0:.1f}s',flush=True)
    exec(compile(redirect_embedded(src,name),name,'exec'),scope)
    end=time.monotonic()
    print(f'M76_PROBE|cell={name}|end={end-PROBE_T0:.1f}s|dt={end-t:.1f}s',flush=True)""")
needle="        modules[name]=text"
patch=r"""
        if name=='runner.py':
            text=text.replace('import os,sys,json,hashlib','import os,sys,json,hashlib,time')
            a="        print(f'PIPELINE CELL {i} START',flush=True)"
            b="        print(f'PIPELINE CELL {i} DONE',flush=True)"
            if text.count(a)!=1 or text.count(b)!=1:raise ValueError('Runner tracing anchors changed')
            text=text.replace(a,"        t=time.monotonic()\n        print(f'M76_PROBE|cell={i}|start={t-float(os.environ[\"M76_PROBE_T0\"]):.1f}s',flush=True)")
            text=text.replace(b,"        end=time.monotonic()\n        print(f'M76_PROBE|cell={i}|end={end-float(os.environ[\"M76_PROBE_T0\"]):.1f}s|dt={end-t:.1f}s',flush=True)")
            compile(text,'<probe inner runner>','exec')
"""
s[2]=s[2].replace(needle,patch+'\n'+needle,1)
s[2]=s[2].replace("    steps=decoded(UPSTREAM_PAYLOAD)","    os.environ['M76_PROBE_T0']=str(PROBE_T0)\n    steps=decoded(UPSTREAM_PAYLOAD)")
s[2]=s[2].replace("            execute(source,f'K0 upstream cell {i}',scope)","            if i==12:source=source.replace('quiet = QUIET_LOGS if quiet is None else quiet','quiet = False')\n            execute(source,f'K0 upstream cell {i}',scope)")
s[2]=s[2].replace('if len(candidate)!=250:','if len(candidate)!=12:')
# Diagnose the shared K0/VT pipeline. Historical calibration needs the full panel.
end=s[2].index('    from collections import Counter',s[2].index('files=run_branches'))
s[2]=s[2][:end]+"""    signal.alarm(0)
    print('M76_PROBE|pre_vt_and_both_branches=PASS|verdict=CONTINUE_M76',flush=True)
"""
for i,c in enumerate(n['cells']):
 compile(s[i],f'<micro probe {i}>','exec')
 c['source']=s[i]
tree=ast.parse(s[0])
v=next(ast.literal_eval(a.value) for a in tree.body if isinstance(a,ast.Assign) and isinstance(a.targets[0],ast.Name) and a.targets[0].id=='FROZEN_B64')
assert hashlib.sha256(v.encode()).hexdigest()=='2a0cb5f621e46dd060d3035f8468166cdb4212d104abbf83d0dc7610511e83c3'
assert n['metadata']['kernelspec']['name']=='python3'
(d/'notebook.ipynb').write_text(json.dumps(n,ensure_ascii=False,separators=(',',':')),encoding='utf8')
slug='casmi26-m76-micro-probe-gpu'
m.update(id='krishnaanchal/'+slug,title=slug,is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=False,machine_shape='NvidiaTeslaT4')
assert [len(m[k+'_sources']) for k in ('competition','dataset','kernel')]==[1,16,4]
(d/'kernel-metadata.json').write_text(json.dumps(m),encoding='utf8')
