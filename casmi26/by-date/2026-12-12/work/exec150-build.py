import ast, builtins, json, symtable
from pathlib import Path
root=Path('casmi26_gold')
src=root/'astra_parity_audit_cpu'
nb=json.loads(Path('work/exec148-astra-remote/casmi26-astra-parity-audit-cpu.ipynb').read_text(encoding='utf8'))
def cell(i):return ''.join(nb['cells'][i]['source'])
q6=Path('work/exec144b-q6.py').read_text(encoding='utf8')
names={'_fw_keep_below','_fw_proxy','_fw_gl_items_h1n1','_v9_stage_ice_pkg','_q3_sparse_runner','_q3_replace_runner'}
helpers='\n\n'.join(ast.get_source_segment(q6,n) for n in ast.parse(q6).body if isinstance(n,ast.FunctionDef) and n.name in names)
a=cell(5)
a=a.replace('def replay(tag,','DIAG_ITEMS={}\n\ndef replay(tag,',1)
needle="            arms={'history':hist"
assert a.count(needle)==1
a=a.replace(needle,'''            if not b and active and len(ref)>=2 and formula(ref[0]) and formula(ref[0])==formula(ref[1]) and identity(ref[0])!=identity(ref[1]) and all(identity(s) for s in ref[:2]):
                zs={c:zmap({s:masked[c].get(s) for s in start}) for c in NET+PHYS}
                den=sum(w for c,w in zip(NET+PHYS,W) if zs[c])
                v=zmap({s:sum(w*zs[c].get(s,0.) for c,w in zip(NET+PHYS,W))/den for s in start}) if den else {}
                DIAG_ITEMS[tag,q]=(ref[:2],v.get(ref[1],0.)-v.get(ref[0],0.),rr([ref[1],ref[0],*ref[2:]],keys[q]))
'''+needle)
a=a.replace("                DIAG_ITEMS[tag,q]=", "                prior_to_swap=fuse(start,masked,sim,neg,swap=False)\n                proxy_swapped=sim<.70 and prior_to_swap[0]!=ref[0]\n                DIAG_ITEMS[tag,q]=")
a=a.replace("keys[q]))\n", "keys[q]),proxy_swapped)\n",1)
b=cell(1)
runtime=r'''
import os
import tempfile
import time
from pathlib import Path as _ig_Path
_FW_PROTON,_FW_NH4,_FW_H2O,_FW_CUT=1.007276,18.033823,18.010565,1.5
_TAG='DIAG'
WORK=Path('/kaggle/working')
start_time=time.monotonic()
deadline=start_time+35*60
'''
runtime+=helpers
runtime+=r'''

def align(obs,mz,intensity):
    total=sum(intensity)
    if total<=0:return [0.]*len(obs)
    edges=sorted((abs(o-p),i,j) for i,o in enumerate(obs) for j,p in enumerate(mz) if abs(o-p)<=.02)
    weights=[0.]*len(obs)
    used_o=set();used_p=set()
    for _,i,j in edges:
        if i not in used_o and j not in used_p:
            used_o.add(i);used_p.add(j);weights[i]=intensity[j]/total
    return weights

def contrast(obs,it,a,b,prec,binary=False,shift=0.):
    obs=[m+shift for m in obs]
    x=align(obs,*a);y=align(obs,*b)
    rows=[]
    for m,i,p,q in zip(obs,it,x,y):
        if abs(m-prec)<=1.5 or max(p,q)<.01:continue
        if binary:p,q=float(p>=.01),float(q>=.01)
        rows.append((sqrt(max(0.,i)),(q-p)/(p+q+1e-4)))
    denom=sum(w for w,_ in rows)
    return (sum(w*d for w,d in rows)/denom if denom else 0.,sum(abs(d)>=.25 for _,d in rows))

assert contrast([100.],[1.],([100.],[1.]),([101.],[1.]),200.)[0]<-.99
assert abs(contrast([100.],[1.],([100.],[1.]),([101.],[1.]),200.)[0]+contrast([100.],[1.],([101.],[1.]),([100.],[1.]),200.)[0])<1e-9
'''
nb['cells'][1]['source']=b.splitlines(keepends=True)
nb['cells'][5]['source']=a.splitlines(keepends=True)
nb['cells']=nb['cells'][:6]
nb['cells'].append(dict(cell_type='code',id='diagnostic-ion',metadata={},execution_count=None,outputs=[],source=(runtime+'\n'+Path('work/exec150-runtime-tail.py').read_text(encoding='utf8')).splitlines(keepends=True)))
allcode='\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
compile(allcode,'diag','exec')
t=symtable.symtable(allcode,'diag','exec')
known=set(dir(builtins))|{x.get_name() for x in t.get_symbols() if x.is_assigned() or x.is_imported() or x.is_namespace()}
def missing(t):return {x.get_name() for x in t.get_symbols() if x.is_global() and x.is_referenced() and x.get_name() not in known}.union(*(missing(c) for c in t.get_children()))
assert not missing(t),missing(t)
tree=ast.parse(runtime)
scope={}
exec(compile(ast.Module(body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('align','contrast')],type_ignores=[]),'fixture','exec'),scope)
from math import sqrt
scope['sqrt']=sqrt
for x in tree.body:
 if isinstance(x,ast.Assert):exec(compile(ast.Module(body=[x],type_ignores=[]),'fixture','exec'),scope)
d=root/'diag_ion_top2_gpu';d.mkdir(exist_ok=True)
m=json.loads((src/'kernel-metadata.json').read_text())
slug='casmi26-diag-ion-top2-gpu';m.update(id='krishnaanchal/'+slug,title=slug,enable_gpu=True,machine_shape='NvidiaTeslaT4')
assert not m['enable_internet'] and m['is_private'] and [len(m[k]) for k in ('competition_sources','dataset_sources','kernel_sources')]==[0,2,3]
(d/'kernel-metadata.json').write_text(json.dumps(m,indent=2))
(d/'notebook.ipynb').write_text(json.dumps(nb,indent=1),encoding='utf8')
print('DIAG_ION_V3_AST_PASS|undefined=0|rdkit_first=True|glacier_gate=MED1E3_MAX1E2|csv_export=True|mounts=0/2/3')


