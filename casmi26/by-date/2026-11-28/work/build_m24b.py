import ast,json
from pathlib import Path
g=Path('casmi26_gold');d=g/'train_fpnet_simnp_v2_bipol';d.mkdir(exist_ok=True)
src=g/'m14_full';nb=json.loads((src/'notebook.ipynb').read_bytes())
w=''.join(nb['cells'][0]['source'])
node=next(n.args[0] for n in ast.walk(ast.parse(w)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
          and isinstance(n.func.value,ast.Name) and n.func.value.id=='trainer' and n.func.attr=='write_text')
t=ast.literal_eval(node).replace('M14|','M24|')
def rep(s,x,y):
 assert s.count(x)==1,x
 return s.replace(x,y,1)
t=rep(t,"G['SIM'] = Simulated(D)","G['SIM'] = Bipolar(D)")
t=rep(t,'target=sim_worker,args=','target=bipolar_worker,args=')
t=rep(t,'evaluation = None if PREFLIGHT else Evaluation(D,PFP)','evaluation = BipolarEvaluation(D,PFP)')
t=rep(t,'step<int(.8*args.max_steps)','step<42320')
t=rep(t,'if prog >= 1.0:',"if step>=46000 or time.time()>=float(os.environ['CASMI_BIPOL_DEADLINE']):")
t=rep(t,"            mrr = self.metrics(np.asarray(rows))[0] if rows else [np.nan]*3","            mrr = self.metrics(np.asarray(rows))[0] if rows else [np.nan]*len(vectors)")
t=rep(t,"zip(('fold0_solo','simnp_solo','ens_fold0_simnp'),mrr)","zip(self.vt_names,mrr)")
i=t.index('        if evaluation is not None and (step % 15000')
j=t.index('    finally:\n        for p in procs',i)
t=t[:i]+'''        if step==42320:
            save_v2(model,'cotrain',step)
        if step in (15000,30000,42320):
            evaluation.run(model,step)
    try:
        if step==46000:
            save_v2(model,'final',step)
            evaluation.run(model,step,final=True)
            emit('DONE','steps=46000')
        else:
            save_v2(model,'partial',step)
            raise RuntimeError(f'Bipolar run stopped at {step}/46000 before the wall-clock guard')
'''+t[j:]
t=rep(t,'\ndef main():','\n'+(g/'scripts/m24_bipol.py').read_text()+'\n\ndef main():')
compile(t,'bipol_trainer','exec')
w=rep(w,ast.get_source_segment(w,node),repr(t)).replace('M14|','M24|')
w=rep(w,"'--max_steps','46827'","'--max_steps','46000','--seed','20261129'")
w=rep(w,"start = time.monotonic()","start = time.monotonic()\nos.environ['CASMI_BIPOL_DEADLINE']=str(time.time()+5.03*3600)")
compile(w,'bipol_notebook','exec')
nb['cells'][0].update(source=w.splitlines(True),execution_count=None,outputs=[])
m=json.loads((src/'kernel-metadata.json').read_bytes())
slug='casmi-fpnet-simnp-v2-bipol';prior=m['id']
m.update(id='krishnaanchal/'+slug,title=slug)
m['kernel_sources']+=['krishnaanchal/casmi26-sim-coconut-neg-corpus',prior,'krishnaanchal/casmi-fpnet-simnp-s2']
(d/'notebook.ipynb').write_text(json.dumps(nb));(d/'kernel-metadata.json').write_text(json.dumps(m))
print('Bipolar syntax and schedule checked')

